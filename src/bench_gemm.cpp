#include "gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using GemmFn = void (*)(int, int, int, const float*, int, const float*, int, float*, int);

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void run_bench(const std::string& name, GemmFn fn,
                      int M, int N, int K, int warmup, int trials,
                      const std::vector<float>& A,
                      const std::vector<float>& B,
                      std::vector<float>& C) {
    for (int w = 0; w < warmup; ++w) {
        fn(M, N, K, A.data(), K, B.data(), N, C.data(), N);
    }

    std::vector<double> times_ms;
    times_ms.reserve(trials);
    for (int t = 0; t < trials; ++t) {
        auto start = std::chrono::steady_clock::now();
        fn(M, N, K, A.data(), K, B.data(), N, C.data(), N);
        auto end = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        times_ms.push_back(ms);
    }

    double med_ms = median(times_ms);
    double flops = 2.0 * static_cast<double>(M) * N * K;
    double gflops = flops / (med_ms * 1e6);

    double checksum = 0.0;
    for (float x : C) checksum += x;

    std::cout << std::left << std::setw(8) << name
              << std::right << std::fixed << std::setprecision(3)
              << "  M=" << M << " N=" << N << " K=" << K
              << "  warmup=" << warmup << " trials=" << trials
              << "  median=" << med_ms << " ms"
              << "  " << gflops << " GFLOP/s"
              << "  checksum=" << checksum << "\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: bench_gemm <naive|ikj|blocked|avx2|omp|all> [M] [N] [K] [warmup] [trials]\n";
        return 1;
    }
    std::string mode = argv[1];
    int M = (argc > 2) ? std::atoi(argv[2]) : 512;
    int N = (argc > 3) ? std::atoi(argv[3]) : M;
    int K = (argc > 4) ? std::atoi(argv[4]) : M;
    int warmup = (argc > 5) ? std::atoi(argv[5]) : 2;
    int trials = (argc > 6) ? std::atoi(argv[6]) : 7;

    std::vector<float> A(static_cast<size_t>(M) * K);
    std::vector<float> B(static_cast<size_t>(K) * N);
    std::vector<float> C(static_cast<size_t>(M) * N, 0.0f);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : A) x = dist(rng);
    for (auto& x : B) x = dist(rng);

    if (mode == "naive" || mode == "all") {
        run_bench("naive", gemm_naive, M, N, K, warmup, trials, A, B, C);
    }
    if (mode == "ikj" || mode == "all") {
        run_bench("ikj", gemm_ikj, M, N, K, warmup, trials, A, B, C);
    }
    if (mode == "blocked" || mode == "all") {
        run_bench("blocked", gemm_blocked, M, N, K, warmup, trials, A, B, C);
    }
    if (mode == "avx2" || mode == "all") {
        run_bench("avx2", gemm_avx2, M, N, K, warmup, trials, A, B, C);
    }
    if (mode == "omp" || mode == "all") {
        run_bench("omp", gemm_omp, M, N, K, warmup, trials, A, B, C);
    }
    return 0;
}
