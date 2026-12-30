// v2.cu — shared memory tiling（無 padding）
//
// 假設：先把 32×32 的 tile 以 coalesced 的方式讀進 shared memory，
//       再「轉置地」從 shared memory 讀出、以 coalesced 的方式寫回。
//       global 端的讀寫都變成 coalesced。
// 代價：從 tile[threadIdx.x][...] 讀出時，同一個 warp 的 32 個 thread
//       讀的是同一欄，位址相隔 32 × 4 = 128 bytes → 全部落在同一個 bank，
//       32-way bank conflict，每次讀取被拆成 32 次。
// 預測：比 v1 快，約 75–90% 的 copy 頻寬；bank conflict 吃掉一部分收益。

#include <cuda_runtime.h>

#define TILE 32
#define BLOCK_ROWS 8

__global__ void matrix_transpose_kernel(const float* __restrict__ input,
                                        float* __restrict__ output,
                                        int rows, int cols) {
    __shared__ float tile[TILE][TILE];

    // 讀：input 的 (y, x)，x 沿欄方向連續 → coalesced
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        if (x < cols && y + j < rows)
            tile[threadIdx.y + j][threadIdx.x] = input[(y + j) * cols + x];
    }

    __syncthreads();

    // 寫：output 的 (y, x)，block 座標對調；x 沿 output 的欄方向連續 → coalesced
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
