// bench.cu — LeetGPU Reduction 本機計時 harness
//
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v1.cu"' bench.cu -o red_v1 && ./red_v1
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v2.cu"' bench.cu -o red_v2 && ./red_v2
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v3.cu"' bench.cu -o red_v3 && ./red_v3
// 參數：./red_v1 [N=4194304] [spec_GBps=1008]
//
// 這題和前兩題不同的地方：
//   1. N = 4,194,304 → 16.8 MB，放得進 4090 的 72 MB L2。
//      cold = 每次計時前先寫 128 MB 洗掉 L2（量 DRAM）；hot = 不洗（資料留在 L2）。
//   2. 理論時間只有約 17 µs，固定開銷佔比很大，所以另外量「開銷底線」：
//      cudaMemset + 空 kernel + cudaDeviceSynchronize，和 solve 的結構相同。
//   3. 實務上限沿用大 N（25M）的 copy kernel，確保量到的是 DRAM 而不是 L2。

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#ifndef SOLUTION
#define SOLUTION "v1.cu"
#endif
#include SOLUTION  // 提供 extern "C" void solve(const float* input, float* output, int N)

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

__global__ void empty_kernel() {}

// pre() 在每次計時之前執行，不算進時間（用來洗 L2）
template <typename F, typename P>
static float median_us(F launch, P pre, int warmup = 5, int iters = 50) {
    for (int i = 0; i < warmup; ++i) { pre(); launch(); }
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    cudaEvent_t s, e;
    CK(cudaEventCreate(&s));
    CK(cudaEventCreate(&e));
    std::vector<float> t(iters);
    for (int i = 0; i < iters; ++i) {
        pre();
        CK(cudaDeviceSynchronize());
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

// output 先放垃圾值 12345，確認 solve 自己有清零
static bool check(int n, bool verbose) {
    std::vector<float> h(n);
    double ref = 0.0, sum_abs = 0.0;
    for (int i = 0; i < n; ++i) {
        h[i] = (float)rand() / RAND_MAX * 2000.0f - 1000.0f;  // 題目範圍 [-1000, 1000]
        ref += h[i];
        sum_abs += fabs((double)h[i]);
    }

    float *in, *out;
    CK(cudaMalloc(&in, (size_t)n * sizeof(float)));
    CK(cudaMalloc(&out, sizeof(float)));
    CK(cudaMemcpy(in, h.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    float garbage = 12345.0f;
    CK(cudaMemcpy(out, &garbage, sizeof(float), cudaMemcpyHostToDevice));

    solve(in, out, n);
    CK(cudaGetLastError());
    float got;
    CK(cudaMemcpy(&got, out, sizeof(float), cudaMemcpyDeviceToHost));

    double err = fabs((double)got - ref);
    double tol = 1e-6 * sum_abs + 1e-3;  // 誤差容許量隨 Σ|x| 放大（float 累加的誤差量級）
    bool ok = err <= tol;
    if (!ok || verbose)
        printf("  N=%-10d got=%.4f ref=%.4f |err|=%.3e  err/sum|x|=%.2e  %s\n",
               n, got, ref, err, err / (sum_abs > 0 ? sum_abs : 1.0), ok ? "ok" : "FAIL");

    CK(cudaFree(in));
    CK(cudaFree(out));
    return ok;
}

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 4194304;
    double spec_GBps = argc > 2 ? atof(argv[2]) : 1008.0;  // RTX 4090 規格頻寬

    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s | N = %d | spec = %.0f GB/s | solution = %s\n",
           p.name, N, spec_GBps, SOLUTION);

    // 邊界：極小、非 32／256 倍數、非 4 倍數、大質數級、測量尺寸、題目上限
    const int edge[] = {1, 2, 3, 4, 5, 31, 32, 33, 255, 256, 257, 1023, 1025, 1000003};
    bool ok = true;
    for (int n : edge) ok = check(n, false) && ok;
    ok = check(N, true) && ok;
    ok = check(100000000, true) && ok;
    printf("correctness: %s\n", ok ? "PASS" : "FAIL");
    if (!ok) return 1;

    // 資料
    float *in, *out;
    CK(cudaMalloc(&in, (size_t)N * sizeof(float)));
    CK(cudaMalloc(&out, sizeof(float)));
    CK(cudaMemset(in, 0, (size_t)N * sizeof(float)));

    // 洗 L2 用的 128 MB
    const size_t FLUSH_BYTES = 128ull << 20;
    char* flush;
    CK(cudaMalloc(&flush, FLUSH_BYTES));
    int flip = 0;
    auto flush_l2 = [&] { CK(cudaMemset(flush, (flip++) & 0xFF, FLUSH_BYTES)); };
    auto no_pre = [] {};

    // DRAM 實務上限：大 N 的 copy（200 MB，遠大於 L2）
    const int NC = 25000000;
    float *ca, *cc;
    CK(cudaMalloc(&ca, (size_t)NC * sizeof(float)));
    CK(cudaMalloc(&cc, (size_t)NC * sizeof(float)));
    CK(cudaMemset(ca, 0, (size_t)NC * sizeof(float)));
    float t_copy = median_us([&] { copy_kernel<<<(NC + 255) / 256, 256>>>(ca, cc, NC); }, no_pre);
    double bw_copy = 2.0 * NC * sizeof(float) / (t_copy * 1e-6) / 1e9;

    // 固定開銷底線：與 solve 相同結構，但 kernel 什麼都不做
    float t_oh = median_us([&] {
        cudaMemset(out, 0, sizeof(float));
        empty_kernel<<<1, 1>>>();
        cudaDeviceSynchronize();
    }, no_pre);

    // solve：cold（洗 L2）與 hot（不洗）
    float t_cold = median_us([&] { solve(in, out, N); }, flush_l2);
    float t_hot = median_us([&] { solve(in, out, N); }, no_pre);

    double Q = (double)N * sizeof(float);  // 只讀不寫（output 只有 4 B）
    double t_min = Q / (spec_GBps * 1e9) * 1e6;
    double bw_cold = Q / (t_cold * 1e-6) / 1e9;
    double bw_hot = Q / (t_hot * 1e-6) / 1e9;
    double t_adj = t_cold - t_oh;
    double bw_adj = t_adj > 0 ? Q / (t_adj * 1e-6) / 1e9 : 0.0;

    printf("\n");
    printf("copy kernel, N=25M (DRAM ceiling): %8.1f us  %7.0f GB/s  (%.1f%% of spec)\n",
           t_copy, bw_copy, 100.0 * bw_copy / spec_GBps);
    printf("overhead floor (memset+empty+sync): %8.1f us\n", t_oh);
    printf("solution, cold (L2 flushed)        : %8.1f us  %7.0f GB/s  (%.1f%% of ceiling)\n",
           t_cold, bw_cold, 100.0 * bw_cold / bw_copy);
    printf("  cold minus overhead floor        : %8.1f us  %7.0f GB/s  (%.1f%% of ceiling)\n",
           t_adj, bw_adj, 100.0 * bw_adj / bw_copy);
    printf("solution, hot (L2 resident)        : %8.1f us  %7.0f GB/s\n", t_hot, bw_hot);
    printf("t_min (spec)                       : %8.1f us\n", t_min);

    CK(cudaFree(in));
    CK(cudaFree(out));
    CK(cudaFree(flush));
    CK(cudaFree(ca));
    CK(cudaFree(cc));
    return 0;
}
