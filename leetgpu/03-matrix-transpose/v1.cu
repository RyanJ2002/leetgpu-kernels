// v1.cu — 樸素版（不用 shared memory）
//
// 假設：讀取 coalesced，但寫入是跨步的 —— 同一個 warp 的 32 個 thread
//       寫到 output 的同一欄、32 個不同列，彼此相隔 rows × 4 bytes。
//       每個 warp store 會打到 32 個不同的 sector，而不是 4 個。
// 預測：約 60–75% 的 copy 頻寬。不會掉到 12.5%（= 4/32），因為同一個 block
//       的 8 個 warp 寫的是相鄰的 8 列，L2 會把它們合併成完整的 sector 再寫回 DRAM。
//
// 註：block 形狀 (32, 8)、每 thread 處理 4 列，與 v2、v3 完全相同，
//     所以 v1 → v2 唯一的差別是「有沒有經過 shared memory」。

#include <cuda_runtime.h>

#define TILE 32
#define BLOCK_ROWS 8

__global__ void matrix_transpose_kernel(const float* __restrict__ input,
                                        float* __restrict__ output,
                                        int rows, int cols) {
    int c = blockIdx.x * TILE + threadIdx.x;   // input 的欄
    int r0 = blockIdx.y * TILE + threadIdx.y;  // input 的列（起點）

    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        int r = r0 + j;
        if (r < rows && c < cols) output[c * rows + r] = input[r * cols + c];
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threads(TILE, BLOCK_ROWS);
    dim3 blocks((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    matrix_transpose_kernel<<<blocks, threads>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
