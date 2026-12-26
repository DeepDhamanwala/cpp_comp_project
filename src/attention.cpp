#include "attention.hpp"
#include "gemm.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

namespace {

void transpose_matrix(int rows, int cols, const float* src, float* dst) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[static_cast<size_t>(c) * rows + r] = src[static_cast<size_t>(r) * cols + c];
        }
    }
}

void scale_and_softmax_rows(int rows, int cols, float scale, float* scores) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        float* row = scores + static_cast<size_t>(r) * cols;

        // Pass 1: scale and find row max for numerical stability (prevents expf overflow).
        float max_val = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < cols; ++c) {
            float v = row[c] * scale;
            row[c] = v;
            if (v > max_val) max_val = v;
        }

        // Pass 2: exponentiate shifted values and sum.
        float sum_exp = 0.0f;
        for (int c = 0; c < cols; ++c) {
            float e = std::exp(row[c] - max_val);
            row[c] = e;
            sum_exp += e;
        }

        // Pass 3: normalize.
        const float inv_sum = 1.0f / sum_exp;
        for (int c = 0; c < cols; ++c) {
            row[c] *= inv_sum;
        }
    }
}

}  // namespace

void self_attention_cpu_timed(int S, int d,
                              const float* Q,
                              const float* K,
                              const float* V,
                              float* O,
                              AttentionTimingsMs& t) {
    using Clock = std::chrono::steady_clock;
    auto ms_between = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    std::vector<float> K_T(static_cast<size_t>(d) * S);
    std::vector<float> scores(static_cast<size_t>(S) * S);

    auto t0 = Clock::now();
    transpose_matrix(S, d, K, K_T.data());
    auto t1 = Clock::now();
    gemm_omp(S, S, d, Q, d, K_T.data(), S, scores.data(), S);
    auto t2 = Clock::now();
    scale_and_softmax_rows(S, S, scale, scores.data());
    auto t3 = Clock::now();
    gemm_omp(S, d, S, scores.data(), S, V, d, O, d);
    auto t4 = Clock::now();

    t.transpose_ms = ms_between(t0, t1);
    t.qk_gemm_ms   = ms_between(t1, t2);
    t.softmax_ms   = ms_between(t2, t3);
    t.pv_gemm_ms   = ms_between(t3, t4);
    t.total_ms     = ms_between(t0, t4);
}

void self_attention_cpu(int S, int d,
                        const float* Q,
                        const float* K,
                        const float* V,
                        float* O) {
    AttentionTimingsMs unused;
    self_attention_cpu_timed(S, d, Q, K, V, O, unused);
}
