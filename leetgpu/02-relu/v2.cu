#include <cuda_runtime.h>

// v2：float4 向量化，每個 thread 處理 4 個元素，尾巴用 scalar 迴圈
__global__ void relu_kernel(const float* __restrict__ input, float* __restrict__ output, int N) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < N) {
        float4 v = reinterpret_cast<const float4*>(input)[i / 4];
        v.x = fmaxf(v.x, 0.0f);
        v.y = fmaxf(v.y, 0.0f);
        v.z = fmaxf(v.z, 0.0f);
        v.w = fmaxf(v.w, 0.0f);
        reinterpret_cast<float4*>(output)[i / 4] = v;
    } else {
        for (; i < N; ++i) output[i] = fmaxf(input[i], 0.0f);
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = ((N + 3) / 4 + threads - 1) / threads;
    relu_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
