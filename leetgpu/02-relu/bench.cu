// bench.cu — LeetGPU ReLU 本機計時 harness
//
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v1.cu"' bench.cu -o v1 && ./v1
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v2.cu"' bench.cu -o v2 && ./v2
//   nvcc -O3 -arch=sm_89 -DSOLUTION='"v3.cu"' bench.cu -o v3 && ./v3
//   （v3 可加 -DBLOCKS_PER_SM=4 / 16 掃參數）
// 參數：./v1 [N=25000000] [spec_GBps=1008]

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

// 這題每個元素的流量：讀 input、寫 output = 8 bytes（與 copy kernel 相同）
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
static bool check(int n) {
    std::vector<float> hIn(n), hOut(n);
    for (int i = 0; i < n; ++i) hIn[i] = (float)rand() / RAND_MAX * 200.0f - 100.0f;
    if (n >= 3) { hIn[0] = -2.0f; hIn[1] = 0.0f; hIn[2] = 2.0f; }  // 負、零、正各一

    float *in, *out;
    size_t bytes = (size_t)n * sizeof(float);
    CK(cudaMalloc(&in, bytes));
    CK(cudaMalloc(&out, bytes));
    CK(cudaMemcpy(in, hIn.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaMemset(out, 0xFF, bytes));

    solve(in, out, n);
    CK(cudaGetLastError());
    CK(cudaMemcpy(hOut.data(), out, bytes, cudaMemcpyDeviceToHost));

    bool ok = true;
    for (int i = 0; i < n; ++i) {
        float ref = hIn[i] > 0.0f ? hIn[i] : 0.0f;
        if (!(hOut[i] == ref)) {  // -0.0f == 0.0f 視為相等
            printf("  N=%d mismatch at %d: input %f, got %f, expected %f\n",
                   n, i, hIn[i], hOut[i], ref);
            ok = false;
            break;
        }
    }
    CK(cudaFree(in));
    CK(cudaFree(out));
    return ok;
}

int main(int argc, char** argv) {
    int N = argc > 1 ? atoi(argv[1]) : 25000000;
    double spec_GBps = argc > 2 ? atof(argv[2]) : 1008.0;  // RTX 4090 規格頻寬

    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s | N = %d | spec = %.0f GB/s | solution = %s\n",
           p.name, N, spec_GBps, SOLUTION);

    const int edge[] = {1, 2, 3, 4, 5, 255, 256, 257, 1023, 1000003};
    bool ok = true;
    for (int n : edge) ok = check(n) && ok;
    ok = check(N) && ok;
    printf("correctness: %s\n", ok ? "PASS" : "FAIL");
    if (!ok) return 1;

    float *in, *out;
    size_t bytes = (size_t)N * sizeof(float);
    CK(cudaMalloc(&in, bytes));
    CK(cudaMalloc(&out, bytes));
    CK(cudaMemset(in, 0, bytes));

    float t_copy = median_us([&] { copy_kernel<<<(N + 255) / 256, 256>>>(in, out, N); });
    double bw_copy = 2.0 * N * sizeof(float) / (t_copy * 1e-6) / 1e9;

    float t_sol = median_us([&] { solve(in, out, N); });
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
