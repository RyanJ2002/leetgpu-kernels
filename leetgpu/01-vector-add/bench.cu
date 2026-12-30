// bench.cu — LeetGPU Vector Addition 本機計時 harness
//
// 編譯與執行（每個版本一個檔案，程式碼與 LeetGPU 上提交的完全相同）：
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v1.cu"' bench.cu -o bench_v1 && ./bench_v1
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v2.cu"' bench.cu -o bench_v2 && ./bench_v2
// 參數：./bench_v1 [N=25000000] [spec_GBps=1008]

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#ifndef SOLUTION
#define SOLUTION "v1.cu"
#endif
#include SOLUTION  // 提供 extern "C" void solve(const float*, const float*, float*, int)

// 這題每個元素的流量：讀 A、讀 B、寫 C = 12 bytes
static const double BYTES_PER_ELEM = 3.0 * sizeof(float);

#define CK(x)                                                                  \
    do {                                                                       \
        cudaError_t e_ = (x);                                                  \
        if (e_ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error: %s at %s:%d\n",                       \
                    cudaGetErrorString(e_), __FILE__, __LINE__);               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// 量「實務上限」用：最單純的 copy，讀 N + 寫 N
__global__ void copy_kernel(const float* __restrict__ A, float* __restrict__ C, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) C[i] = A[i];
}

// 每次 launch 各自用 event 計時，回傳中位數（µs）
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

// 正確性：C 先填 0xFF（= NaN），沒被寫到的元素一定會比對失敗
static bool check(int n) {
    std::vector<float> hA(n), hB(n), hC(n);
    for (int i = 0; i < n; ++i) {
        hA[i] = (float)rand() / RAND_MAX * 200.0f - 100.0f;
        hB[i] = (float)rand() / RAND_MAX * 200.0f - 100.0f;
    }
    float *A, *B, *C;
    size_t bytes = (size_t)n * sizeof(float);
    CK(cudaMalloc(&A, bytes));
    CK(cudaMalloc(&B, bytes));
    CK(cudaMalloc(&C, bytes));
    CK(cudaMemcpy(A, hA.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(B, hB.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemset(C, 0xFF, bytes));

    solve(A, B, C, n);
    CK(cudaGetLastError());
    CK(cudaMemcpy(hC.data(), C, bytes, cudaMemcpyDeviceToHost));

    bool ok = true;
    for (int i = 0; i < n; ++i) {
        float ref = hA[i] + hB[i];
        if (!(hC[i] == ref)) {
            printf("  N=%d mismatch at %d: got %f, expected %f\n", n, i, hC[i], ref);
            ok = false;
            break;
        }
    }
    CK(cudaFree(A));
    CK(cudaFree(B));
    CK(cudaFree(C));
    return ok;
}

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 25000000;
    double spec_GBps = argc > 2 ? atof(argv[2]) : 1008.0;  // RTX 4090 規格頻寬

    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s | N = %d | spec = %.0f GB/s | solution = %s\n",
           p.name, N, spec_GBps, SOLUTION);

    // 邊界測資：1、非 4 的倍數、非 block size 的倍數、大質數級長度、測量尺寸
    const int edge[] = {1, 2, 3, 4, 5, 255, 256, 257, 1023, 1000003};
    bool ok = true;
    for (int n : edge) ok = check(n) && ok;
    ok = check(N) && ok;
    printf("correctness: %s\n", ok ? "PASS" : "FAIL");
    if (!ok) return 1;

    float *A, *B, *C;
    size_t bytes = (size_t)N * sizeof(float);
    CK(cudaMalloc(&A, bytes));
    CK(cudaMalloc(&B, bytes));
    CK(cudaMalloc(&C, bytes));
    CK(cudaMemset(A, 0, bytes));
    CK(cudaMemset(B, 0, bytes));

    float t_copy = median_us([&] { copy_kernel<<<(N + 255) / 256, 256>>>(A, C, N); });
    double bw_copy = 2.0 * N * sizeof(float) / (t_copy * 1e-6) / 1e9;

    float t_sol = median_us([&] { solve(A, B, C, N); });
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

    CK(cudaFree(A));
    CK(cudaFree(B));
    CK(cudaFree(C));
    return 0;
}
