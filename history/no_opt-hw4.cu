#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>
#include <cuda_runtime.h>


double getTimeStamp() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double) tv.tv_usec/1000000 + tv.tv_sec;
}

int B, N, d;
float *Q, *K, *V, *O;

void input(char *input_filename);
void output(char *output_filename);


// Computes Attn[i,j] = dot(q[i], k[j]) * scalar
__global__
void kernel_QK(float *Att, const float *Q, const float *K, int N, int d, float scalar) {
    int i = blockIdx.y;
    int j = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= N || j >= N) return;

    float sum = 0.0f;
    for (int t = 0; t < d; t++)
        sum += Q[i*d + t] * K[j*d + t];

    Att[i*N + j] = sum * scalar;
}


// Row-wise softmax
__global__
void kernel_softmax(float *Att, int N) {
    int i = blockIdx.x; // row index
    if (i >= N) return;

    // Find max
    float maxval = -1e30f;
    for (int j = 0; j < N; j++)
        maxval = fmaxf(maxval, Att[i*N + j]);

    // Compute exp
    float sum = 0.0f;
    for (int j = 0; j < N; j++) {
        float v = expf(Att[i*N + j] - maxval);
        Att[i*N + j] = v;
        sum += v;
    }

    // Normalize
    for (int j = 0; j < N; j++)
        Att[i*N + j] /= sum;
}


// Computes O[i,j] = Σ_t Att[i,t] * V[t,j]
__global__
void kernel_AttV(float *O, const float *Att, const float *V, int N, int d) {
    int i = blockIdx.y;
    int j = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= N || j >= d) return;

    float sum = 0.0f;
    for (int t = 0; t < N; t++)
        sum += Att[i*N + t] * V[t*d + j];

    O[i*d + j] = sum;
}

void self_attention_gpu(float *q, float *k, float *v, float *o) {

    float *d_Q, *d_K, *d_V, *d_O, *d_Att;

    size_t qkv_bytes = N * d * sizeof(float);
    size_t att_bytes = N * N * sizeof(float);

    cudaMalloc(&d_Q, qkv_bytes);
    cudaMalloc(&d_K, qkv_bytes);
    cudaMalloc(&d_V, qkv_bytes);
    cudaMalloc(&d_O, qkv_bytes);
    cudaMalloc(&d_Att, att_bytes);

    cudaMemcpy(d_Q, q, qkv_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, k, qkv_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, v, qkv_bytes, cudaMemcpyHostToDevice);

    dim3 grid_QK((N+31)/32, N);
    dim3 block_QK(32);

    kernel_QK<<<grid_QK, block_QK>>>(d_Att, d_Q, d_K, N, d, 1.0f / sqrtf((float)d));

    kernel_softmax<<<N, 1>>>(d_Att, N);

    dim3 grid_AV((d+31)/32, N);
    dim3 block_AV(32);

    kernel_AttV<<<grid_AV, block_AV>>>(d_O, d_Att, d_V, N, d);

    cudaMemcpy(o, d_O, qkv_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);
    cudaFree(d_Att);
}


int main(int argc, char *argv[]) {
    if (argc != 3) {
        printf("Usage: %s <input_filename> <output_filename>\n", argv[0]);
        return 1;
    }

    input(argv[1]);

    double start = getTimeStamp();

    for (int i = 0; i < B; i++) {
        self_attention_gpu(
            Q + (i*N*d),
            K + (i*N*d),
            V + (i*N*d),
            O + (i*N*d)
        );
    }

    double end = getTimeStamp();
    printf("(B,N,d) = (%d, %d, %d)\n", B, N, d);
    printf("CUDA Time: %.3f s\n", end - start);

    output(argv[2]);
    return 0;
}



/* ================================================================================================
   INPUT / OUTPUT
================================================================================================ */

void input(char *input_filename) {
    FILE *file = fopen(input_filename, "rb");

    fread(&B, sizeof(int), 1, file);
    fread(&N, sizeof(int), 1, file);
    fread(&d, sizeof(int), 1, file);

    Q = (float*)malloc(B*N*d*sizeof(float));
    K = (float*)malloc(B*N*d*sizeof(float));
    V = (float*)malloc(B*N*d*sizeof(float));
    O = (float*)malloc(B*N*d*sizeof(float));

    for (int i = 0; i < B; i++) {
        fread(Q + i*N*d, sizeof(float), N*d, file);
        fread(K + i*N*d, sizeof(float), N*d, file);
        fread(V + i*N*d, sizeof(float), N*d, file);
    }

    memset(O, 0, B*N*d*sizeof(float));
    fclose(file);
}

void output(char *output_filename) {
    FILE *file = fopen(output_filename, "wb");
    fwrite(O, sizeof(float), B*N*d, file);
    fclose(file);

    free(Q);
    free(K);
    free(V);
    free(O);
}
