// v3.cu — shared memory tiling + padding（提交用）
//
// 假設：與 v2 唯一的差別是 tile 宣告成 [32][33]。多出的一欄讓每一列的起點
//       錯開一個 bank：tile[i][k] 落在 bank (i × 33 + k) mod 32 = (i + k) mod 32。
//       讀同一欄時，32 個 thread 落在 32 個不同的 bank → 沒有 bank conflict。
// 成本：shared memory 從 4,096 B 增加到 4,224 B，對駐留率沒有影響。
// 預測：約 90–98% 的 copy 頻寬，接近 copy。

#include <cuda_runtime.h>

#define TILE 32
#define BLOCK_ROWS 8

__global__ void matrix_transpose_kernel(const float* __restrict__ input,
                                        float* __restrict__ output,
                                        int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];  // +1 padding

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        if (x < cols && y + j < rows)
            tile[threadIdx.y + j][threadIdx.x] = input[(y + j) * cols + x];
    }

    __syncthreads();

    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        if (x < rows && y + j < cols)
            output[(y + j) * rows + x] = tile[threadIdx.x][threadIdx.y + j];
    }
}

// input, output are device pointers
extern "C" void solve(const float* input, float* output, int rows, int cols) {
    dim3 threads(TILE, BLOCK_ROWS);
    dim3 blocks((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    matrix_transpose_kernel<<<blocks, threads>>>(input, output, rows, cols);
    cudaDeviceSynchronize();
}
