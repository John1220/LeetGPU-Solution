// https://leetgpu.com/challenges/reverse-array

#include <cuda_runtime.h>

__global__ void reverse_array(float* input, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= N / 2) return;
    float temp = input[i];
    int opposite = N - 1 - i;
    input[i] = input[opposite];
    input[opposite] = temp;
}

// input is device pointer
extern "C" void solve(float* input, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    reverse_array<<<blocksPerGrid, threadsPerBlock>>>(input, N);
    cudaDeviceSynchronize();
}