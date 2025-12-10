// attention_cuda.cu
// nvcc -O3 -arch=sm_70 -o attention_cuda attention_cuda.cu
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <sys/time.h>
#include <cuda_runtime.h>

#define TILE 32           // tile size for QK and MulAttV (tune: 16 or 32)
#define SOFTMAX_BLOCK 256 // threads per block for softmax (tune)

#define cudaCheck(err) __cudaCheck((err), __FILE__, __LINE__)
inline void __cudaCheck(cudaError_t err, const char *file, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error %s:%d: %s\n", file, line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

double getTimeStamp() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double) tv.tv_usec/1000000 + tv.tv_sec;
}

int B, N, d;
float *h_Q, *h_K, *h_V, *h_O;

void input_host(const char *input_filename) {
    FILE *file = fopen(input_filename, "rb");
    if (!file) { perror("fopen input"); exit(1); }
    fread(&B, sizeof(int), 1, file);
    fread(&N, sizeof(int), 1, file);
    fread(&d, sizeof(int), 1, file);
    size_t total = (size_t)B * N * d;
    h_Q = (float*)malloc(total * sizeof(float));
    h_K = (float*)malloc(total * sizeof(float));
    h_V = (float*)malloc(total * sizeof(float));
    h_O = (float*)malloc(total * sizeof(float));
    for (int i = 0; i < B; ++i) {
        fread(h_Q + (size_t)i * N * d, sizeof(float), N * d, file);
        fread(h_K + (size_t)i * N * d, sizeof(float), N * d, file);
        fread(h_V + (size_t)i * N * d, sizeof(float), N * d, file);
    }
    memset(h_O, 0x00, total * sizeof(float));
    fclose(file);
}

void output_host(const char *output_filename) {
    FILE *file = fopen(output_filename, "wb");
    if (!file) { perror("fopen output"); exit(1); }
    fwrite(h_O, sizeof(float), (size_t)B * N * d, file);
    free(h_Q); free(h_K); free(h_V); free(h_O);
    fclose(file);
}

__global__ void qk_dot_scaled_kernel(const float* __restrict__ Q,
                                     const float* __restrict__ K,
                                     float* __restrict__ Out,
                                     int N, int d, float scalar) {
    __shared__ float sQ[TILE][TILE]; // [tileRow][tileK]
    __shared__ float sK[TILE][TILE]; // [tileK][tileCol] (stores K rows' k-chunk)

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;
    int row = blockRow * TILE + threadIdx.y; // i
    int col = blockCol * TILE + threadIdx.x; // j

    float acc = 0.0f;

    for (int kChunk = 0; kChunk < d; kChunk += TILE) {
        // load sQ[ty][tx] = Q[row, kChunk + tx]
        int q_k = kChunk + threadIdx.x;
        if (row < N && q_k < d) {
            sQ[threadIdx.y][threadIdx.x] = Q[row * (size_t)d + q_k];
        } else {
            sQ[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // load sK[ty][tx] = K[col, kChunk + ty] ; note we store transposed chunk
        int k_k = kChunk + threadIdx.y;
        if (col < N && k_k < d) {
            sK[threadIdx.y][threadIdx.x] = K[col * (size_t)d + k_k];
        } else {
            sK[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < TILE && (kChunk + kk) < d; ++kk) {
            acc += sQ[threadIdx.y][kk] * sK[kk][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < N && col < N) {
        Out[row * (size_t)N + col] = acc * scalar;
    }
}

__global__ void softmax_rowwise_kernel(const float* __restrict__ in, float* __restrict__ out, int N) {
    extern __shared__ float sdata[]; // size = blockDim.x
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int stride = blockDim.x;

    // 1) compute row max
    float local_max = -INFINITY;
    for (int j = tid; j < N; j += stride) {
        float v = in[row * (size_t)N + j];
        if (v > local_max) local_max = v;
    }
    sdata[tid] = local_max;
    __syncthreads();

    // reduce to find max
    for (int s = stride >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float a = sdata[tid];
            float b = sdata[tid + s];
            sdata[tid] = a > b ? a : b;
        }
        __syncthreads();
    }
    float row_max = sdata[0];

    // 2) compute exponentials and local sum
    float local_sum = 0.0f;
    for (int j = tid; j < N; j += stride) {
        float e = expf(in[row * (size_t)N + j] - row_max);
        out[row * (size_t)N + j] = e; // temporarily store exp
        local_sum += e;
    }
    sdata[tid] = local_sum;
    __syncthreads();

    // reduce to get row_sum
    for (int s = stride >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    float row_sum = sdata[0];

    // 3) normalize
    for (int j = tid; j < N; j += stride) {
        out[row * (size_t)N + j] = out[row * (size_t)N + j] / row_sum;
    }
}

/*
  Kernel: mul_att_v_kernel
  Computes Out = Att (N x N) * V (N x d)
  Att: row-major [i * N + t]
  V: row-major [t * d + j]
  Out: row-major [i * d + j]
  Tiling: block computes TILE x TILE sub-block; inner k loop over N in chunks of TILE
*/
__global__ void mul_att_v_kernel(const float* __restrict__ Att,
                                 const float* __restrict__ V,
                                 float* __restrict__ Out,
                                 int N, int d) {
    __shared__ float sA[TILE][TILE]; // Att tile [tileRow][tileK]
    __shared__ float sB[TILE][TILE]; // V tile   [tileK][tileCol]

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;
    int row = blockRow * TILE + threadIdx.y; // i
    int col = blockCol * TILE + threadIdx.x; // j (dimension d)

    float acc = 0.0f;

    for (int kChunk = 0; kChunk < N; kChunk += TILE) {
        // load Att[row, kChunk + tx]
        int a_k = kChunk + threadIdx.x;
        if (row < N && a_k < N) {
            sA[threadIdx.y][threadIdx.x] = Att[row * (size_t)N + a_k];
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }
        // load V[kChunk + ty, col]
        int v_k = kChunk + threadIdx.y;
        if (col < d && v_k < N) {
            sB[threadIdx.y][threadIdx.x] = V[v_k * (size_t)d + col];
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < TILE && (kChunk + kk) < N; ++kk) {
            acc += sA[threadIdx.y][kk] * sB[kk][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < d) {
        Out[row * (size_t)d + col] = acc;
    }
}


int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("Usage: %s <input_filename> <output_filename>\n", argv[0]);
        return 1;
    }

    input_host(argv[1]);

    float *d_Q = NULL, *d_K = NULL, *d_V = NULL, *d_Att = NULL, *d_O = NULL;
    size_t mat_qkv = (size_t)N * d * sizeof(float);
    size_t mat_att = (size_t)N * N * sizeof(float);
    size_t mat_o   = (size_t)N * d * sizeof(float);

    cudaCheck(cudaMalloc(&d_Q, mat_qkv));
    cudaCheck(cudaMalloc(&d_K, mat_qkv));
    cudaCheck(cudaMalloc(&d_V, mat_qkv));
    cudaCheck(cudaMalloc(&d_Att, mat_att));
    cudaCheck(cudaMalloc(&d_O, mat_o));

    double start = getTimeStamp();

    dim3 grid_qk( (N + TILE - 1)/TILE, (N + TILE - 1)/TILE );
    dim3 block_qk( TILE, TILE );

    // softmax one block per row
    int threads_soft = (N < SOFTMAX_BLOCK) ? 1 << (32 - __builtin_clz(N-1)) : SOFTMAX_BLOCK;
    if (threads_soft < 32) threads_soft = 32;
    if (threads_soft > 1024) threads_soft = 1024;
    dim3 grid_soft(N,1,1);
    dim3 block_soft(threads_soft,1,1);
    size_t shared_soft = threads_soft * sizeof(float);

    // MulAttV grid
    dim3 grid_mul( (d + TILE - 1)/TILE, (N + TILE - 1)/TILE );
    dim3 block_mul(TILE, TILE);

    float scalar = 1.0f / sqrtf((float)d);

    for (int b = 0; b < B; ++b) {
        // copy Q,K,V for batch b
        float *hQ = h_Q + b * N * d;
        float *hK = h_K + b * N * d;
        float *hV = h_V + b * N * d;
        float *hO = h_O + b * N * d;

        cudaCheck(cudaMemcpy(d_Q, hQ, mat_qkv, cudaMemcpyHostToDevice));
        cudaCheck(cudaMemcpy(d_K, hK, mat_qkv, cudaMemcpyHostToDevice));
        cudaCheck(cudaMemcpy(d_V, hV, mat_qkv, cudaMemcpyHostToDevice));
        // Q * K^T -> d_Att
        qk_dot_scaled_kernel<<<grid_qk, block_qk>>>(d_Q, d_K, d_Att, N, d, scalar);
        cudaCheck(cudaGetLastError());

        // softmax row
        softmax_rowwise_kernel<<<grid_soft, block_soft, shared_soft>>>(d_Att, d_Att, N);
        cudaCheck(cudaGetLastError());

        // Att * V -> d_O
        mul_att_v_kernel<<<grid_mul, block_mul>>>(d_Att, d_V, d_O, N, d);
        cudaCheck(cudaGetLastError());

        // copy result back to host
        cudaCheck(cudaMemcpy(hO, d_O, mat_o, cudaMemcpyDeviceToHost));
    }

    cudaCheck(cudaDeviceSynchronize());
    double end = getTimeStamp();

    printf("(B, N, d): (%d, %d, %d)\n", B, N, d);
    printf("Time: %.3f seconds\n", end - start);

    output_host(argv[2]);

    return 0;
}
