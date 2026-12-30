#include <cuda_runtime.h>

// v2：float4 向量化，每個 thread 處理 4 個元素，尾巴用 scalar 迴圈
// v3 實驗：把下面的 THREADS 改成 512 或 1024 另存成 v3_512.cu / v3_1024.cu
#ifndef THREADS
#define THREADS 256
#endif

__global__ void vector_add(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int N) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < N) {
        float4 a = reinterpret_cast<const float4*>(A)[i / 4];
        float4 b = reinterpret_cast<const float4*>(B)[i / 4];
        reinterpret_cast<float4*>(C)[i / 4] =
            make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    } else {
        for (; i < N; ++i) C[i] = A[i] + B[i];
    }
}

// A, B, C are device pointers
extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threads = THREADS;
    int blocks = ((N + 3) / 4 + threads - 1) / threads;
    vector_add<<<blocks, threads>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
