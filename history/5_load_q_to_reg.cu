#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <sys/time.h>
#include <cuda_runtime.h>

#define TILE_SIZE 32  // Standard tile size (Bc and Br)
#define D_SIZE 64     // Fixed head dimension for unrolling

#define cudaCheckError(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess) 
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

void input(char *input_filename);
void output(char *output_filename);
double getTimeStamp() {
    struct timeval tv;
    gettimeofday( &tv, NULL );
    return (double) tv.tv_usec/1000000 + tv.tv_sec;
}

int B, N, d;
float *h_Q, *h_K, *h_V, *h_O;
float *d_Q, *d_K, *d_V, *d_O;

__global__ void flash_attention_kernel_opt(
    const float* __restrict__ Q, 
    const float* __restrict__ K, 
    const float* __restrict__ V, 
    float* __restrict__ O, 
    int N, int d, float softmax_scale) 
{
    const int batch_idx = blockIdx.y;
    const int br_idx = blockIdx.x;          // which Q-block (row block)
    const int tid = threadIdx.x;            // 0..TILE_SIZE-1
    const int TILE = TILE_SIZE;

    const long long batch_offset = (long long)batch_idx * N * d;
    const float* q_batch = Q + batch_offset;
    const float* k_batch = K + batch_offset;
    const float* v_batch = V + batch_offset;
    float* o_batch = O + batch_offset;

    // Shared memory layout: only for K/V tile.
    // stride = d + 1 to reduce bank conflicts
    extern __shared__ float smem[];
    int smem_stride = d + 1;
    float* s_KV = smem; // size: TILE * smem_stride

    // Load this thread's Q-row entirely into registers (q_reg).
    // This is the primary change: Q is stationary so keep in regs.
    float q_reg[D_SIZE];
    #pragma unroll
    for (int x = 0; x < D_SIZE; ++x) q_reg[x] = 0.0f;
    const int q_row = br_idx * TILE + tid; // global row index of Q for this thread
    const float* q_ptr = q_batch + q_row * d;
    #pragma unroll
    for (int x = 0; x < D_SIZE; ++x) {
        if (x < d) q_reg[x] = q_ptr[x];
    }

    // Output accumulator in registers
    float acc_o[D_SIZE];
    #pragma unroll
    for (int x = 0; x < D_SIZE; ++x) acc_o[x] = 0.0f;

    // Online softmax running stats for this Q-row
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    // how many K/V tiles
    const int Tc = (N + TILE - 1) / TILE;

    // Local arrays to hold scores for the current K tile (per-thread)
    float score[TILE_SIZE];

    for (int tj = 0; tj < Tc; ++tj) {
        const int k_row_start = tj * TILE;
        const float* k_ptr = k_batch + k_row_start * d;

        // --- Load K tile into shared memory ---
        // Each thread loads one row of the K tile (tid maps to row)
        // As N % TILE == 0 per your check, tid < TILE is safe.
        #pragma unroll
        for (int x = 0; x < D_SIZE; ++x) {
            if (x < d) s_KV[tid * smem_stride + x] = k_ptr[tid * d + x];
        }
        __syncthreads();

        // --- Compute raw scores = dot(Q_row, K_rows) * softmax_scale ---
        // For each K-row (t) in the tile compute dot product.
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            float dot = 0.0f;
            // dot = sum_x q_reg[x] * s_KV[t][x]
            #pragma unroll
            for (int x = 0; x < D_SIZE; ++x) {
                if (x < d) dot += q_reg[x] * s_KV[t * smem_stride + x];
            }
            score[t] = dot * softmax_scale;
        }

        // --- Online softmax: update running max and partitions ---
        // Find max in this tile
        float local_max = -FLT_MAX;
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            if (score[t] > local_max) local_max = score[t];
        }

        // combine maxima
        float new_max = fmaxf(m_i, local_max);
        float exp_m_i = expf(m_i - new_max);      // scale old acc
        float exp_local_max = expf(local_max - new_max); // used below

        // scale previous accumulators
        if (l_i != 0.0f) {
            // scale existing acc_o by exp(m_i - new_max)
            #pragma unroll
            for (int x = 0; x < D_SIZE; ++x) {
                if (x < d) acc_o[x] *= exp_m_i;
            }
        }

        // compute exp(score - new_max) and its sum over t
        float tile_sum = 0.0f;
        #pragma unroll
        for (int t = 0; t < TILE; ++t) {
            float exp_s = expf(score[t] - new_max);
            score[t] = exp_s; // now holds softmax numerator contribution
            tile_sum += exp_s;
        }

        // update l_i and m_i
        l_i = l_i * exp_m_i + tile_sum;
        m_i = new_max;

        __syncthreads();

        // --- Load V tile into shared memory (reuse s_KV) ---
        const float* v_ptr = v_batch + k_row_start * d;
        #pragma unroll
        for (int x = 0; x < D_SIZE; ++x) {
            if (x < d) s_KV[tid * smem_stride + x] = v_ptr[tid * d + x];
        }
        __syncthreads();

        // --- Accumulate acc_o += sum_t score[t] * V[t] ---
        // For each feature dimension x, accumulate
        #pragma unroll
        for (int x = 0; x < D_SIZE; ++x) {
            if (x < d) {
                float pv = 0.0f;
                #pragma unroll
                for (int t = 0; t < TILE; ++t) {
                    pv += score[t] * s_KV[t * smem_stride + x];
                }
                acc_o[x] += pv;
            }
        }
        __syncthreads();
    } // end tiles loop

    // --- Final normalization ---
    float inv_l = 1.0f / l_i;
    float* o_ptr = o_batch + q_row * d;
    #pragma unroll
    for (int x = 0; x < D_SIZE; ++x) {
        if (x < d) o_ptr[x] = acc_o[x] * inv_l;
    }
}


int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("Usage: %s <input_filename> <output_filename>\n", argv[0]);
        return 1;
    }

    input(argv[1]);

    size_t size_bytes = B * N * d * sizeof(float);
    cudaCheckError(cudaMalloc((void**)&d_Q, size_bytes));
    cudaCheckError(cudaMalloc((void**)&d_K, size_bytes));
    cudaCheckError(cudaMalloc((void**)&d_V, size_bytes));
    cudaCheckError(cudaMalloc((void**)&d_O, size_bytes));

    cudaCheckError(cudaMemcpy(d_Q, h_Q, size_bytes, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_K, h_K, size_bytes, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemcpy(d_V, h_V, size_bytes, cudaMemcpyHostToDevice));
    cudaCheckError(cudaMemset(d_O, 0, size_bytes));

    // Configuration
    int br = TILE_SIZE; // 32
    dim3 blockDim(br);
    dim3 gridDim(N / br, B);
    
    // Shared memory: 2 tiles (Q + KV) * stride
    // stride = d + 1
    size_t smem_size = TILE_SIZE * (d + 1) * sizeof(float);

    double start, end;
    start = getTimeStamp();

    flash_attention_kernel_opt<<<gridDim, blockDim, smem_size>>>(
        d_Q, d_K, d_V, d_O, N, d, 1.0f / sqrtf((float)d)
    );
    cudaCheckError(cudaDeviceSynchronize());

    end = getTimeStamp();
    
    printf("(B, N, d): (%d, %d, %d)\n", B, N, d);
    printf("Time: %.3f seconds\n", end - start);

    cudaCheckError(cudaMemcpy(h_O, d_O, size_bytes, cudaMemcpyDeviceToHost));

    output(argv[2]);


    return 0;
}

void input(char *input_filename) {
    FILE *file = fopen(input_filename, "rb");
    if (!file) { printf("Error opening input file\n"); exit(1); }

    fread(&B, sizeof(int), 1, file);
    fread(&N, sizeof(int), 1, file);
    fread(&d, sizeof(int), 1, file);

    if (d > D_SIZE) {
        printf("Error: This kernel supports max d=%d, but input d=%d\n", D_SIZE, d);
        exit(1);
    }

    if (N % 32 != 0) {
        printf("Error: N must be divisible by block size 32\n");
        exit(1);
    }

    h_Q = (float *)malloc(B * N * d * sizeof(float));
    h_K = (float *)malloc(B * N * d * sizeof(float));
    h_V = (float *)malloc(B * N * d * sizeof(float));
    h_O = (float *)malloc(B * N * d * sizeof(float));

    for (int i = 0; i < B; i++) {
        fread(h_Q + (i * N * d), sizeof(float), N * d, file);
        fread(h_K + (i * N * d), sizeof(float), N * d, file);
        fread(h_V + (i * N * d), sizeof(float), N * d, file);
    }
    memset(h_O, 0x00, B * N * d * sizeof(float));

    fclose(file);
}

void output(char *output_filename) {
    FILE *file = fopen(output_filename, "wb");
    if (!file) { printf("Error opening output file\n"); exit(1); }

    fwrite(h_O, sizeof(float), B * N * d, file);

    fclose(file);
}