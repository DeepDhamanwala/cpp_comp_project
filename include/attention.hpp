#pragma once

// Single-head scaled dot-product self-attention (row-major float32):
//   O = softmax((Q * K^T) / sqrt(d)) * V
// Q, K, V, O: S x d (row-major, contiguous, leading dimension d).
void self_attention_cpu(int S, int d,
                        const float* Q,
                        const float* K,
                        const float* V,
                        float* O);

struct AttentionTimingsMs {
    double transpose_ms = 0.0;
    double qk_gemm_ms = 0.0;
    double softmax_ms = 0.0;
    double pv_gemm_ms = 0.0;
    double total_ms = 0.0;
};

void self_attention_cpu_timed(int S, int d,
                              const float* Q,
                              const float* K,
                              const float* V,
                              float* O,
                              AttentionTimingsMs& t);
