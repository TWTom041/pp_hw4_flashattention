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

// OPTIMIZATIONS APPLIED:
// 1. Tiled Shared Memory access (2D loading similar to the normal attention code).
// 2. Padding to avoid bank conflicts (smem_stride).
// 3. Register blocking for accumulation (acc_o).
// 4. Loop unrolling for fixed dimensions.
// 5. Online Softmax (FlashAttention standard).

__global__ void flash_attention_kernel_opt(
    const float* __restrict__ Q, 
    const float* __restrict__ K, 
    const float* __restrict__ V, 
    float* __restrict__ O, 
    int N, int d, float softmax_scale) 
{
    // Grid dimensions: x=Tr (row blocks of Q), y=Batch
    int batch_idx = blockIdx.y;
    int br_idx = blockIdx.x; 
    
    // Local thread indices
    int tid = threadIdx.x;       // Linear thread ID (0..blockDim.x-1)
    int tx = threadIdx.x % TILE_SIZE; // Column in tile
    int ty = threadIdx.x / TILE_SIZE; // Row in tile (if blockDim > TILE)
    
    // Offsets for this batch
    long long batch_offset = (long long)batch_idx * N * d;
    const float* q_batch = Q + batch_offset;
    const float* k_batch = K + batch_offset;
    const float* v_batch = V + batch_offset;
    float* o_batch = O + batch_offset;

    // -------------------------------------------------------
    // SHARED MEMORY SETUP
    // -------------------------------------------------------
    // We need space for Q tile (Br x d) and K/V tile (Bc x d).
    // Stride = d + 1 to avoid bank conflicts.
    int smem_stride = d + 1;
    
    extern __shared__ float smem[];
    float* s_Qi = smem;                        // Size: TILE_SIZE * smem_stride
    float* s_KVj = smem + TILE_SIZE * smem_stride; // Size: TILE_SIZE * smem_stride

    // Registers for output accumulation
    float acc_o[D_SIZE];
    #pragma unroll
    for(int x = 0; x < D_SIZE; x++) acc_o[x] = 0.0f;

    // Registers for online softmax
    float l_i = 0.0f;
    float m_i = -FLT_MAX;

    // -------------------------------------------------------
    // LOAD Q TILE (Stationary)
    // -------------------------------------------------------
    // Q tile corresponds to row range [br_idx * TILE_SIZE, (br_idx+1) * TILE_SIZE)
    // Total elements = TILE_SIZE * d. 
    // With 32 threads, each thread loads 'd' elements.
    
    int q_row_start = br_idx * TILE_SIZE;
    
    // Pointer to the start of this Q tile in global memory
    const float* q_ptr = q_batch + q_row_start * d;

    // Collaborative load:
    // Each thread loads one row of Q (since blockDim=32 and TILE=32).
    // This is efficient if d is a multiple of 4, but we can't use float4.
    // We use a simple loop.
    for (int x = 0; x < d; x++) {
        s_Qi[tid * smem_stride + x] = q_ptr[tid * d + x];
    }

    __syncthreads();

    // -------------------------------------------------------
    // LOOP OVER K/V BLOCKS
    // -------------------------------------------------------
    int Tc = (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int j = 0; j < Tc; j++) {
        // -----------------------------------------
        // LOAD K TILE
        // -----------------------------------------
        int k_row_start = j * TILE_SIZE;
        const float* k_ptr = k_batch + k_row_start * d;

        // Collaborative load K into s_KVj
        // Thread 'tid' loads row 'tid' of the K tile
        for (int x = 0; x < d; x++) {
            s_KVj[tid * smem_stride + x] = k_ptr[tid * d + x];
        }

        __syncthreads();

        // -----------------------------------------
        // COMPUTE ATTENTION SCORE (S = Q * K^T)
        // -----------------------------------------
        // We compute a row of S for the specific thread 'tid' (which represents a row in Q).
        // We iterate over all columns of K^T (which are rows of K in s_KVj).
        
        float score[TILE_SIZE];
        float row_m_prev = m_i;
        float local_max = -FLT_MAX;

        for (int t = 0; t < TILE_SIZE; t++) {
            float dot = 0.0f;
            
            // Unroll the dot product loop
            #pragma unroll
            for (int x = 0; x < D_SIZE; x++) {
                if (x < d) {
                    // s_Qi[tid][x] * s_K[t][x]
                    // Both accesses are conflict-free with padding
                    dot += s_Qi[tid * smem_stride + x] * s_KVj[t * smem_stride + x];
                }
            }
            
            score[t] = dot * softmax_scale;
            local_max = fmaxf(local_max, score[t]);
        }

        // -----------------------------------------
        // ONLINE SOFTMAX UPDATE
        // -----------------------------------------
        float m_i_new = fmaxf(m_i, local_max);
        float exp_diff = expf(m_i - m_i_new);
        float exp_diff_local = expf(local_max - m_i_new); // Optimization: not strictly needed if we recompute per score

        float row_sum_exp = 0.0f;
        
        // Rescale accumulator (O)
        #pragma unroll
        for (int x = 0; x < D_SIZE; x++) {
            acc_o[x] *= exp_diff;
        }

        // Calculate exp scores and sum
        #pragma unroll
        for (int t = 0; t < TILE_SIZE; t++) {
            score[t] = expf(score[t] - m_i_new);
            row_sum_exp += score[t];
        }

        // Update running sum l_i
        l_i = l_i * exp_diff + row_sum_exp;
        m_i = m_i_new;

        __syncthreads();

        // -----------------------------------------
        // LOAD V TILE
        // -----------------------------------------
        // We reuse s_KVj for V to save shared memory
        const float* v_ptr = v_batch + k_row_start * d; // k_row_start matches v_row_start indices

        for (int x = 0; x < d; x++) {
            s_KVj[tid * smem_stride + x] = v_ptr[tid * d + x];
        }

        __syncthreads();

        // -----------------------------------------
        // ACCUMULATE OUTPUT (O += S * V)
        // -----------------------------------------
        // O[row] += sum(score[t] * V[t])
        
        #pragma unroll
        for (int x = 0; x < D_SIZE; x++) {
            if (x < d) {
                float pv = 0.0f;
                
                #pragma unroll
                for (int t = 0; t < TILE_SIZE; t++) {
                    // score[t] is the probability for the t-th vector in V tile
                    // V[t][x] is stored in s_KVj[t * stride + x]
                    pv += score[t] * s_KVj[t * smem_stride + x];
                }
                acc_o[x] += pv;
            }
        }
        
        __syncthreads();
    }

    // -------------------------------------------------------
    // WRITE OUTPUT
    // -------------------------------------------------------
    // Final normalization
    float inv_l_i = 1.0f / l_i;
    
    // Write back to global memory
    float* o_ptr = o_batch + q_row_start * d;
    
    for (int x = 0; x < d; x++) {
        o_ptr[tid * d + x] = acc_o[x] * inv_l_i;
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
    size_t smem_size = 2 * TILE_SIZE * (d + 1) * sizeof(float);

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