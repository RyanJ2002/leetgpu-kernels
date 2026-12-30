// v1.cu — shared memory 樹狀歸約 + 每個 block 一次 atomicAdd
//
// 假設：每個 thread 讀 1 個元素進 shared memory，block 內用 log2(256) = 8 步
//       對半相加（sequential addressing，沒有 bank conflict），
//       最後由 thread 0 把 block 的部分和 atomicAdd 到 output。
// 代價：每個 block 只讀 1 KB 卻要做 8 次 __syncthreads，大部分時間花在歸約樹而不是讀取；
//       共 16,384 個 block → 16,384 次 atomicAdd 打在同一個位址上。
// 預測（cold）：35–50 µs，約 40–55% 的 DRAM 上限。

#include <cuda_runtime.h>

#define THREADS 256

__global__ void reduce_kernel(const float* __restrict__ input, float* __restrict__ output, int N) {
    __shared__ float s[THREADS];
    int tid = threadIdx.x;
    int i = blockIdx.x * THREADS + tid;

    s[tid] = (i < N) ? input[i] : 0.0f;
    __syncthreads();

    for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }

    if (tid == 0) atomicAdd(output, s[0]);
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    cudaMemset(output, 0, sizeof(float));  // output 不保證是 0，必須自己清
    int blocks = (N + THREADS - 1) / THREADS;
    reduce_kernel<<<blocks, THREADS>>>(input, output, N);
    cudaDeviceSynchronize();
}
