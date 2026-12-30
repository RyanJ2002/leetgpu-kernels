// v2.cu — 改用 warp shuffle 歸約（其餘與 v1 相同：每 thread 1 個元素、每 block 一次 atomic）
//
// 假設：warp 內 32 個值用 __shfl_down_sync 在 register 之間直接交換，5 步完成，
//       不經過 shared memory、不需要 __syncthreads。block 內只剩 1 次 __syncthreads
//       （8 個 warp 的部分和寫進 shared，再由第 0 個 warp 加總）。
// 預測（cold）：比 v1 快 15–25%，約 28–40 µs。仍然每 thread 只讀 1 個元素，
//       讀取量太少、在途資料不足，離 DRAM 上限還有距離。

#include <cuda_runtime.h>

#define THREADS 256

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;  // 只有 lane 0 拿到完整的和
}

__global__ void reduce_kernel(const float* __restrict__ input, float* __restrict__ output, int N) {
    __shared__ float warp_sums[THREADS / 32];
    int tid = threadIdx.x;
    int lane = tid & 31;   // warp 內編號 0..31
    int warp = tid >> 5;   // block 內第幾個 warp 0..7
    int i = blockIdx.x * THREADS + tid;

    float v = (i < N) ? input[i] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();

    if (warp == 0) {
        v = (lane < THREADS / 32) ? warp_sums[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) atomicAdd(output, v);
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    cudaMemset(output, 0, sizeof(float));
    int blocks = (N + THREADS - 1) / THREADS;
    reduce_kernel<<<blocks, THREADS>>>(input, output, N);
    cudaDeviceSynchronize();
}
