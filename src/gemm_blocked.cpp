#include "gemm.hpp"
#include <algorithm>

void gemm_ikj(int M, int N, int K,
              const float* A, int lda,
              const float* B, int ldb,
              float* C, int ldc) {
    // zero output rows once since we accumulate across k
    for (int i = 0; i < M; ++i) {
        std::fill_n(C + i * ldc, N, 0.0f);
    }

    for (int i = 0; i < M; ++i) {
        float* c_row = C + i * ldc;
        for (int k = 0; k < K; ++k) {
            const float a_ik = A[i * lda + k];
            const float* b_row = B + k * ldb;
            // contiguous stride 1 reads from b_row and read/write to c_row
            for (int j = 0; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

void gemm_blocked(int M, int N, int K,
                  const float* A, int lda,
                  const float* B, int ldb,
                  float* C, int ldc) {
    // each 64x64 float32 tile is 64*64*4 = 16 KiB.
    // on my processor Ryzen AI 9 HX 370: L1d = 48 KiB/core, L2 = 1 MiB/core, L3 = 16 MiB. !!! please change acc to ur processors!
    constexpr int BM = 64;
    constexpr int BK = 64;
    constexpr int BN = 64;

    for (int i = 0; i < M; ++i) {
        std::fill_n(C + i * ldc, N, 0.0f);
    }

    for (int ii = 0; ii < M; ii += BM) {
        const int i_end = std::min(ii + BM, M);
        for (int kk = 0; kk < K; kk += BK) {
            const int k_end = std::min(kk + BK, K);
            for (int jj = 0; jj < N; jj += BN) {
                const int j_end = std::min(jj + BN, N);

                for (int i = ii; i < i_end; ++i) {
                    float* c_row = C + i * ldc;
                    for (int k = kk; k < k_end; ++k) {
                        const float a_ik = A[i * lda + k];
                        const float* b_row = B + k * ldb;
                        for (int j = jj; j < j_end; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}
