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

// OPTIMIZATION: Coalesced Memory Access without Vector Types
// Strategy: Threads collaborate to load tiles.
// Threads in a warp (0-31) read consecutive floats from global memory.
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
    
    extern __shared__ float smem[];
    float* s_Qi = smem;           // Size: br * d
    float* s_KVj = smem + br * d; // Size: bc * d

    float acc_o[D_SIZE]; 
    #pragma unroll
    for(int x = 0; x < D_SIZE; x++) acc_o[x] = 0.0f;

    // -------------------------------------------------------
    // LOADING Q: Coalesced Global Access
    // -------------------------------------------------------
    // We need to load a tile of [br, d] (32 x 64).
    // Total elements = 32 * 64 = 2048 floats.
    // Total threads = 32.
    // Each thread loads (32*64)/32 = 64 elements.
    
    // Global Q pointer for this block row (tr)
    // Q shape is [N, d]. We want rows [tr*br : (tr+1)*br].
    float* q_ptr_base = q_batch + (tr * br) * d;

    // Loop to cover the dimension 'd'.
    // Since blockDim.x is usually smaller than d * br, we iterate.
    // To ensure coalescing, tid must be the lowest index.
    // We treat the [br, d] tile as a 1D array of size br*d.
    // Thread k loads indices k, k+blockDim.x, k+2*blockDim.x...
    
    for (int i = tid; i < br * d; i += blockDim.x) {
        // Map linear index 'i' back to row/col for shared memory storage if needed,
        // or just copy linearly if layout matches.
        // Global Memory Access: q_ptr_base[i]
        // Thread 0 reads 0, Thread 1 reads 1... -> PERFECT COALESCING
        s_Qi[i] = q_ptr_base[i];
    }
    
    __syncthreads();

    for (int j = 0; j < Tc; j++) {
        // -------------------------------------------------------
        // LOADING K: Coalesced Global Access
        // -------------------------------------------------------
        // We need to load a tile of [bc, d] (32 x 64).
        // K shape is [N, d]. Rows [j*bc : (j+1)*bc].
        float* k_ptr_base = k_batch + (j * bc) * d;

        for (int i = tid; i < bc * d; i += blockDim.x) {
            s_KVj[i] = k_ptr_base[i];
        }

        __syncthreads();

        float score[BLOCK_SIZE];
        float local_max = -FLT_MAX;

        // Compute attention scores (S = Q * K^T)
        // Q tile: [br, d], K tile: [bc, d] (stored linearly)
        // We are computing row 'tid' of S.
        // Q vector: s_Qi[tid * d ... tid * d + d-1]
        // K vectors: s_KVj[t * d ... t * d + d-1]
        
        for (int t = 0; t < bc; t++) {
            float dot = 0.0f;
            #pragma unroll
            for (int x = 0; x < D_SIZE; x++) {
                if (x < d) {
                    dot += s_Qi[tid * d + x] * s_KVj[t * d + x];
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
        // LOADING V: Coalesced Global Access
        // -------------------------------------------------------
        // We need to load a tile of [bc, d] (32 x 64).
        // Reuse s_KVj buffer.
        float* v_ptr_base = v_batch + (j * bc) * d;

        for (int i = tid; i < bc * d; i += blockDim.x) {
            s_KVj[i] = v_ptr_base[i];
        }

        __syncthreads();

        // Update output accumulator (O += P * V)
        // s_KVj now holds V [bc, d]
        #pragma unroll
        for (int x = 0; x < D_SIZE; x++) {
            if (x < d) {
                float pv = 0.0f;
                #pragma unroll
                for (int t = 0; t < BLOCK_SIZE; t++) {
                    pv += score[t] * s_KVj[t * d + x];
                }
                acc_o[x] = acc_o[x] * exp_diff + pv;
            }
        }
    }

    // -------------------------------------------------------
    // STORING O: Coalesced Global Access
    // -------------------------------------------------------
    // We have computed acc_o for row 'tid' in registers.
    // However, writing directly from registers to global memory 
    // (o_batch[(tr * br + tid) * d + x] = val)
    // is NOT coalesced because thread 0 writes to index 0, thread 1 writes to index d (64)...
    // That is strided access.
    
    // Solution: Write results to Shared Memory first, then write to Global Memory coalesced.
    // Reuse s_Qi as output buffer since we are done with Q.
    
    float inv_li = 1.0f / l_i;
    
    // 1. Write local thread results to shared memory row-wise (no conflict, standard layout)
    for (int x = 0; x < d; x++) {
        s_Qi[tid * d + x] = acc_o[x] * inv_li;
    }
    
    __syncthreads();

    // 2. Read from shared memory and write to global memory in a coalesced manner
    // O target: [br, d] tile starting at O + (tr * br) * d
    float* o_ptr_base = o_batch + (tr * br) * d;

    // Similar to loading: treat the tile as a 1D array
    for (int i = tid; i < br * d; i += blockDim.x) {
        o_ptr_base[i] = s_Qi[i];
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
    
    size_t smem_size = (br * d + br * d) * sizeof(float);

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
    // With coalesced loading logic, d%4 constraint is strictly no longer needed for loading,
    // but we keep alignment checks generally.
    // N%32 is still required due to tiling.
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