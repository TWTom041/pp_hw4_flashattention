#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <sys/time.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 32  // br and bc
#define D_SIZE 64      // Assuming d=64 for this optimized kernel

// CUDA Error checking macro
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

// OPTIMIZATION: Coalesced Memory Access + Shared Memory Padding
// Strategy: Threads collaborate to load tiles.
// Threads in a warp (0-31) read consecutive floats from global memory.
// Padding is added to shared memory to avoid 32-way bank conflicts when accessing columns.
__global__ void flash_attention_kernel(float* Q, float* K, float* V, float* O, int N, int d, float softmax_scale) {
    int tz = blockIdx.y;
    int tr = blockIdx.x;
    int tid = threadIdx.x;

    int br = blockDim.x; // 32
    int bc = BLOCK_SIZE; // 32
    int Tc = N / bc;

    // Global offsets
    int batch_offset = tz * N * d;
    float* q_batch = Q + batch_offset;
    float* k_batch = K + batch_offset;
    float* v_batch = V + batch_offset;
    float* o_batch = O + batch_offset;

    float l_i = 0.0f;
    float m_i = -FLT_MAX;
    
    // -------------------------------------------------------
    // SHARED MEMORY PADDING
    // -------------------------------------------------------
    // Original stride: d (64). 64 % 32 == 0 -> 32-way bank conflict.
    // New stride: d + 1 (65). 65 % 32 == 1 -> Conflict free.
    // We need to allocate slightly more shared memory and adjust indexing.
    int smem_stride = d + 1; 
    
    extern __shared__ float smem[];
    float* s_Qi = smem;                // Size: br * smem_stride
    float* s_KVj = smem + br * smem_stride; // Size: bc * smem_stride

    float acc_o[D_SIZE]; 
    #pragma unroll
    for(int x = 0; x < D_SIZE; x++) acc_o[x] = 0.0f;

    // -------------------------------------------------------
    // LOADING Q
    // -------------------------------------------------------
    float* q_ptr_base = q_batch + (tr * br) * d;

    // We iterate linearly over the tile elements. 
    // We must map linear index 'i' to (row, col) to apply padding in shared memory.
    // Total elements to load = br * d
    for (int i = tid; i < br * d; i += blockDim.x) {
        // Global load is coalesced (contiguous logical indices)
        float val = q_ptr_base[i];
        
        // Map to padded shared memory
        int row = i / d;
        int col = i % d;
        s_Qi[row * smem_stride + col] = val;
    }
    
    __syncthreads();

    for (int j = 0; j < Tc; j++) {
        // -------------------------------------------------------
        // LOADING K
        // -------------------------------------------------------
        float* k_ptr_base = k_batch + (j * bc) * d;

        for (int i = tid; i < bc * d; i += blockDim.x) {
            float val = k_ptr_base[i];
            int row = i / d;
            int col = i % d;
            s_KVj[row * smem_stride + col] = val;
        }

        __syncthreads();

        float score[BLOCK_SIZE];
        float local_max = -FLT_MAX;

        // Compute attention scores (S = Q * K^T)
        // Accessing s_Qi[tid * smem_stride + x]
        // Thread 0: 0 * 65 + x -> Bank (0+x)%32
        // Thread 1: 1 * 65 + x -> Bank (1+x)%32
        // No conflicts.
        
        for (int t = 0; t < bc; t++) {
            float dot = 0.0f;
            #pragma unroll
            for (int x = 0; x < D_SIZE; x++) {
                if (x < d) {
                    dot += s_Qi[tid * smem_stride + x] * s_KVj[t * smem_stride + x];
                }
            }
            score[t] = dot * softmax_scale;
            local_max = fmaxf(local_max, score[t]);
        }

        // Softmax normalization (online)
        float m_i_prev = m_i;
        m_i = fmaxf(m_i, local_max);
        
        float l_i_new = 0.0f;
        float exp_diff = expf(m_i_prev - m_i);

        #pragma unroll
        for (int t = 0; t < BLOCK_SIZE; t++) {
            score[t] = expf(score[t] - m_i);
            l_i_new += score[t];
        }

        l_i = exp_diff * l_i + l_i_new;

        __syncthreads(); 
        
        // -------------------------------------------------------
        // LOADING V
        // -------------------------------------------------------
        float* v_ptr_base = v_batch + (j * bc) * d;

        for (int i = tid; i < bc * d; i += blockDim.x) {
            float val = v_ptr_base[i];
            int row = i / d;
            int col = i % d;
            s_KVj[row * smem_stride + col] = val;
        }

        __syncthreads();

        // Update output accumulator (O += P * V)
        #pragma unroll
        for (int x = 0; x < D_SIZE; x++) {
            if (x < d) {
                float pv = 0.0f;
                #pragma unroll
                for (int t = 0; t < BLOCK_SIZE; t++) {
                    // s_KVj access is also conflict free here due to broadcast mechanism or padding
                    pv += score[t] * s_KVj[t * smem_stride + x];
                }
                acc_o[x] = acc_o[x] * exp_diff + pv;
            }
        }
    }

    // -------------------------------------------------------
    // STORING O
    // -------------------------------------------------------
    
    float inv_li = 1.0f / l_i;
    
    // 1. Write to Shared Memory (Padded)
    for (int x = 0; x < d; x++) {
        s_Qi[tid * smem_stride + x] = acc_o[x] * inv_li;
    }
    
    __syncthreads();

    // 2. Read from Shared Memory and write to Global Memory
    float* o_ptr_base = o_batch + (tr * br) * d;

    for (int i = tid; i < br * d; i += blockDim.x) {
        int row = i / d;
        int col = i % d;
        o_ptr_base[i] = s_Qi[row * smem_stride + col];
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

    int br = 32;
    dim3 blockDim(br);
    dim3 gridDim(N / br, B);
    
    // Adjust shared memory size for padding
    int smem_stride = d + 1;
    size_t smem_size = (br * smem_stride + br * smem_stride) * sizeof(float);

    double start, end;
    start = getTimeStamp();

    flash_attention_kernel<<<gridDim, blockDim, smem_size>>>(d_Q, d_K, d_V, d_O, N, d, 1.0f / sqrtf(d));
    cudaCheckError(cudaDeviceSynchronize());

    end = getTimeStamp();
    
    printf("(B, N, d): (%d, %d, %d)\n", B, N, d);
    printf("Time: %.3f seconds\n", end - start);

    cudaCheckError(cudaMemcpy(h_O, d_O, size_bytes, cudaMemcpyDeviceToHost));

    output(argv[2]);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);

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

    free(h_Q);
    free(h_K);
    free(h_V);
    free(h_O);

    fclose(file);
}