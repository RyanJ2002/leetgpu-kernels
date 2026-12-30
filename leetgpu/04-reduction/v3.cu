// v3.cu — v2 + thread coarsening（grid-stride + float4），block 數固定一波（提交用）
//
// 假設：每個 thread 先在 register 裡累加約 21 個元素（約 5 個 float4），再做一次 v2 的 block 歸約。
//       block 數 = SM 數 × 每 SM 可駐留數 = 128 × 6 = 768，剛好一波。
//       歸約樹與 atomic 的成本被攤到 21 倍的元素上；atomic 從 16,384 次降到 768 次；
//       每個 thread 有連續的 float4 load，在途資料量足夠吃滿頻寬。
// 預測（cold）：22–27 µs。扣掉固定開銷後接近 DRAM 上限。

#include <cuda_runtime.h>

#define THREADS 256

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__global__ void reduce_kernel(const float* __restrict__ input, float* __restrict__ output, int N) {
    __shared__ float warp_sums[THREADS / 32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int gtid = blockIdx.x * THREADS + tid;
    int stride = gridDim.x * THREADS;

    // 1. 每個 thread 在 register 裡累加自己負責的元素
    float v = 0.0f;
    int n4 = N / 4;
    const float4* in4 = reinterpret_cast<const float4*>(input);
    for (int k = gtid; k < n4; k += stride) {
        float4 a = in4[k];
        v += (a.x + a.y) + (a.z + a.w);
    }
    int t = n4 * 4 + gtid;  // 尾巴最多 3 個元素
    if (t < N) v += input[t];

    // 2. 與 v2 相同的 block 歸約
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
    static int sms = 0;
    if (sms == 0) {
        int dev;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    int per_sm = 1536 / THREADS;                         // sm_89：每 SM 最多 1,536 threads → 6 個 block
    int needed = (N / 4 + THREADS - 1) / THREADS;        // 不需要比這更多的 block
    int blocks = sms * per_sm;
    if (blocks > needed) blocks = needed;
    if (blocks < 1) blocks = 1;

    cudaMemset(output, 0, sizeof(float));
    reduce_kernel<<<blocks, THREADS>>>(input, output, N);
    cudaDeviceSynchronize();
}
