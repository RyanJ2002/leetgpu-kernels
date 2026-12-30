// bench.cu — LeetGPU Matrix Transpose 本機計時 harness
//
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v1.cu"' bench.cu -o tr_v1 && ./tr_v1
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v2.cu"' bench.cu -o tr_v2 && ./tr_v2
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v3.cu"' bench.cu -o tr_v3 && ./tr_v3
// 參數：./tr_v1 [rows=7000] [cols=6000] [spec_GBps=1008]

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#ifndef SOLUTION
#define SOLUTION "v1.cu"
#endif
#include SOLUTION  // 提供 extern "C" void solve(const float* input, float* output, int rows, int cols)

// 這題每個元素的流量：讀 input、寫 output = 8 bytes（與 copy 相同）
static const double BYTES_PER_ELEM = 2.0 * sizeof(float);

#define CK(x)                                                                  \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error: %s at %s:%d\n",                       \
                    cudaGetErrorString(e_), __FILE__, __LINE__);               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

__global__ void copy_kernel(const float* __restrict__ A, float* __restrict__ C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i];
}

template <typename F>
static float median_us(F launch, int warmup = 5, int iters = 50) {
    for (int i = 0; i < warmup; ++i) launch();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    cudaEvent_t s, e;
    CK(cudaEventCreate(&s));
    CK(cudaEventCreate(&e));
    std::vector<float> t(iters);
    for (int i = 0; i < iters; ++i) {
        CK(cudaEventRecord(s));
        launch();
        CK(cudaEventRecord(e));
        CK(cudaEventSynchronize(e));
        float ms;
        CK(cudaEventElapsedTime(&ms, s, e));
        t[i] = ms * 1000.0f;
    }
    CK(cudaGetLastError());
    CK(cudaEventDestroy(s));
    CK(cudaEventDestroy(e));
    std::sort(t.begin(), t.end());
    return t[iters / 2];
}

// output 先填 0xFF（= NaN），沒被寫到的元素一定會比對失敗
static bool check(int rows, int cols) {
    size_t n = (size_t)rows * cols;
    std::vector<float> hIn(n), hOut(n);
    for (size_t i = 0; i < n; ++i) hIn[i] = (float)rand() / RAND_MAX * 200.0f - 100.0f;

    float *in, *out;
    size_t bytes = n * sizeof(float);
    CK(cudaMalloc(&in, bytes));
    CK(cudaMalloc(&out, bytes));
    CK(cudaMemcpy(in, hIn.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemset(out, 0xFF, bytes));

    solve(in, out, rows, cols);
    CK(cudaGetLastError());
    CK(cudaMemcpy(hOut.data(), out, bytes, cudaMemcpyDeviceToHost));

    bool ok = true;
    for (int r = 0; r < rows && ok; ++r) {
        for (int c = 0; c < cols; ++c) {
            float got = hOut[(size_t)c * rows + r];
            float ref = hIn[(size_t)r * cols + c];
            if (!(got == ref)) {
                printf("  %dx%d mismatch at input (%d,%d): got %f, expected %f\n",
                       rows, cols, r, c, got, ref);
                ok = false;
                break;
            }
        }
    }
    CK(cudaFree(in));
    CK(cudaFree(out));
    return ok;
}

int main(int argc, char** argv) {
    int rows = argc > 1 ? atoi(argv[1]) : 7000;
    int cols = argc > 2 ? atoi(argv[2]) : 6000;
    double spec_GBps = argc > 3 ? atof(argv[3]) : 1008.0;  // RTX 4090 規格頻寬
    int N = rows * cols;

    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s | rows = %d, cols = %d | spec = %.0f GB/s | solution = %s\n",
           p.name, rows, cols, spec_GBps, SOLUTION);

    // 邊界：1×1、題目兩個範例、單列／單欄、不是 32 倍數、長寬差很多、最大尺寸
    const int edge[][2] = {{1, 1}, {2, 3}, {3, 1}, {1, 3}, {1, 1000}, {1000, 1},
                           {31, 33}, {33, 31}, {32, 32}, {17, 1000}, {1000, 17},
                           {8192, 8192}};
    bool ok = true;
    for (auto& d : edge) ok = check(d[0], d[1]) && ok;
    ok = check(rows, cols) && ok;
    printf("correctness: %s\n", ok ? "PASS" : "FAIL");
    if (!ok) return 1;

    float *in, *out;
    size_t bytes = (size_t)N * sizeof(float);
    CK(cudaMalloc(&in, bytes));
    CK(cudaMalloc(&out, bytes));
    CK(cudaMemset(in, 0, bytes));

    float t_copy = median_us([&] { copy_kernel<<<(N + 255) / 256, 256>>>(in, out, N); });
    double bw_copy = 2.0 * N * sizeof(float) / (t_copy * 1e-6) / 1e9;

    float t_sol = median_us([&] { solve(in, out, rows, cols); });
    double Q = BYTES_PER_ELEM * N;
    double bw_sol = Q / (t_sol * 1e-6) / 1e9;
    double t_min = Q / (spec_GBps * 1e9) * 1e6;

    printf("\n");
    printf("copy kernel (practical ceiling): %8.1f us  %7.0f GB/s  (%.1f%% of spec)\n",
           t_copy, bw_copy, 100.0 * bw_copy / spec_GBps);
    printf("solution                       : %8.1f us  %7.0f GB/s\n", t_sol, bw_sol);
    printf("  vs practical ceiling         : %.1f%%\n", 100.0 * bw_sol / bw_copy);
    printf("  vs spec                      : %.1f%%\n", 100.0 * bw_sol / spec_GBps);
    printf("  t_min (spec)                 : %.1f us\n", t_min);

    CK(cudaFree(in));
    CK(cudaFree(out));
    return 0;
}
