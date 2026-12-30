#include <cuda_runtime.h>

// v3：float4 + grid-stride loop，block 數固定為 SM 數 × BLOCKS_PER_SM
// 假設：較少的 block、每個 thread 跑多輪，可以減少 block 排程開銷
#ifndef BLOCKS_PER_SM
#define BLOCKS_PER_SM 8
#endif

__global__ void relu_kernel(const float* __restrict__ input, float* __restrict__ output, int N) {
    int n4 = N / 4;
    const float4* in4 = reinterpret_cast<const float4*>(input);
    float4* out4 = reinterpret_cast<float4*>(output);
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (int i = tid; i < n4; i += stride) {
        float4 v = in4[i];
        v.x = fmaxf(v.x, 0.0f);
        v.y = fmaxf(v.y, 0.0f);
        v.z = fmaxf(v.z, 0.0f);
        v.w = fmaxf(v.w, 0.0f);
        out4[i] = v;
    }

    // 尾巴：最多 3 個元素，由前 3 個 thread 處理
    int t = n4 * 4 + tid;
    if (t < N) output[t] = fmaxf(input[t], 0.0f);
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int N) {
    static int sms = 0;
    if (sms == 0) {
        int dev;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    }
    int threads = 256;
    int needed = (N / 4 + threads - 1) / threads;  // 不需要比這更多的 block
    int blocks = sms * BLOCKS_PER_SM;
    if (blocks > needed) blocks = needed;
    if (blocks < 1) blocks = 1;
    relu_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
