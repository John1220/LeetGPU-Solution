// https://leetgpu.com/challenges/softmax

#include <cuda_runtime.h>
#include <math_constants.h>   // CUDART_INF_F
#include <math.h>             // expf

// --- Max reduction (per-block) ---
__global__ void blockMaxKernel(const float* __restrict__ input, int N,
                               float* __restrict__ blockMax) {
    __shared__ float s[256];                    // threadsPerBlock <= 256
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    float m = -CUDART_INF_F;
    for (; idx < N; idx += stride) m = fmaxf(m, input[idx]);

    s[tid] = m;
    __syncthreads();

    // 并行归约
    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (tid < step) s[tid] = fmaxf(s[tid], s[tid + step]);
        __syncthreads();
    }
    if (tid == 0) blockMax[blockIdx.x] = s[0];
}

__global__ void finalMaxKernel(const float* __restrict__ blockMax, int nBlocks,
                               float* __restrict__ maxOut) {
    __shared__ float s[256];
    int tid = threadIdx.x;

    float m = -CUDART_INF_F;
    for (int i = tid; i < nBlocks; i += blockDim.x) m = fmaxf(m, blockMax[i]);

    s[tid] = m;
    __syncthreads();

    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (tid < step) s[tid] = fmaxf(s[tid], s[tid + step]);
        __syncthreads();
    }
    if (tid == 0) *maxOut = s[0];
}

// --- y = exp(x - *d_xmax) ---
__global__ void expShiftKernel(const float* __restrict__ input, int N,
                               const float* __restrict__ d_xmax,
                               float* __restrict__ output) {
    float xmax = d_xmax[0]; // read once into a register
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; idx < N; idx += stride) {
        output[idx] = expf(input[idx] - xmax);
    }
}

// --- Sum reduction of y (per-block then final) ---
__global__ void blockSumKernel(const float* __restrict__ data, int N,
                               float* __restrict__ blockSum) {
    __shared__ float s[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    float acc = 0.0f;
    for (; idx < N; idx += stride) acc += data[idx];

    s[tid] = acc;
    __syncthreads();

    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (tid < step) s[tid] += s[tid + step];
        __syncthreads();
    }
    if (tid == 0) blockSum[blockIdx.x] = s[0];
}

__global__ void finalSumKernel(const float* __restrict__ blockSum, int nBlocks,
                               float* __restrict__ sumOut) {
    __shared__ float s[256];
    int tid = threadIdx.x;

    float acc = 0.0f;
    for (int i = tid; i < nBlocks; i += blockDim.x) acc += blockSum[i];

    s[tid] = acc;
    __syncthreads();

    for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
        if (tid < step) s[tid] += s[tid + step];
        __syncthreads();
    }
    if (tid == 0) *sumOut = s[0];
}

// --- Normalize: output[i] /= *d_sum ---
__global__ void normalizeKernel(float* __restrict__ output, int N,
                                const float* __restrict__ d_sum) {
    float s = d_sum[0]; // > 0 since at least one exp(0)=1 when N>0
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; idx < N; idx += stride) {
        output[idx] /= s;
    }
}

// Host wrapper: softmax(input) -> output
extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) return;

    const int threads = 256;
    int blocks = (N + threads - 1) / threads;
    if (blocks < 1) blocks = 1;

    // Temp device buffers
    float *d_blockMax = nullptr, *d_blockSum = nullptr;
    float *d_max = nullptr, *d_sum = nullptr;
    cudaMalloc(&d_blockMax, blocks * sizeof(float));
    cudaMalloc(&d_blockSum, blocks * sizeof(float));
    cudaMalloc(&d_max, sizeof(float));
    cudaMalloc(&d_sum, sizeof(float));

    // 1) max
    blockMaxKernel<<<blocks, threads>>>(input, N, d_blockMax);
    finalMaxKernel<<<1, threads>>>(d_blockMax, blocks, d_max);

    // 2) y = exp(x - max)  (written into output)
    expShiftKernel<<<blocks, threads>>>(input, N, d_max, output);

    // 3) sum_y
    blockSumKernel<<<blocks, threads>>>(output, N, d_blockSum);
    finalSumKernel<<<1, threads>>>(d_blockSum, blocks, d_sum);

    // 4) normalize
    normalizeKernel<<<blocks, threads>>>(output, N, d_sum);

    cudaFree(d_blockMax);
    cudaFree(d_blockSum);
    cudaFree(d_max);
    cudaFree(d_sum);
    cudaDeviceSynchronize();
}
