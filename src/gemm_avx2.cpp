#include "gemm.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

// micro kernel tile dimensions for AVX2/FMA (256-bit YMM = 8 floats)
// 6 x 16 = 6 * 2 = 12 YMM accumulator registers
// + 2 YMM registers for B + 1 YMM register for broadcast A = 15 / 16 YMM regs
constexpr int MR = 6;
constexpr int NR = 16;

// cache blocking dimensions for my processor( Ryzen AI 9 HX 370) pls change vals acc to processors
// (L1d = 48 KiB/core, L2 = 1 MiB/core, L3 = 16 MiB shared):
//   B micro-panel (KC x NR): 256 x 16 x 4B =  16 KiB  (fits in L1d)
//   A macro-panel (MC x KC):  96 x 256 x 4B =  96 KiB  (fits in L2)
//   B macro-panel (KC x NC): 256 x 512 x 4B = 512 KiB  (fits in L2 / L3)
constexpr int MC = 96;   // multiple of MR (6)
constexpr int KC = 256;
constexpr int NC = 512;  // multiple of NR (16)

struct AlignedBuffer {
    float* ptr = nullptr;

    explicit AlignedBuffer(size_t count) {
        size_t bytes = count * sizeof(float);
        bytes = (bytes + 31) & ~static_cast<size_t>(31);
        ptr = static_cast<float*>(std::aligned_alloc(32, bytes));
    }
    ~AlignedBuffer() { std::free(ptr); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
};

// packing mc x kc submatrix of A into contiguous (mc/MR) micro-panels of shape (kc x MR)
// zero pads the last panel if mc is not a multiple of MR
void pack_A(int mc, int kc, const float* A, int lda, float* Apack) {
    for (int i = 0; i < mc; i += MR) {
        const int mr = std::min(MR, mc - i);
        for (int k = 0; k < kc; ++k) {
            for (int r = 0; r < mr; ++r) {
                Apack[r] = A[(i + r) * lda + k];
            }
            for (int r = mr; r < MR; ++r) {
                Apack[r] = 0.0f;
            }
            Apack += MR;
        }
    }
}

// packing kc x nc submatrix of B into contiguous (nc/NR) micro-panels of shape (kc x NR)
// zero pads the last panel if nc is not a multiple of NR.
void pack_B(int kc, int nc, const float* B, int ldb, float* Bpack) {
    for (int j = 0; j < nc; j += NR) {
        const int nr = std::min(NR, nc - j);
        for (int k = 0; k < kc; ++k) {
            const float* src = B + k * ldb + j;
            std::memcpy(Bpack, src, static_cast<size_t>(nr) * sizeof(float));
            if (nr < NR) {
                std::memset(Bpack + nr, 0, static_cast<size_t>(NR - nr) * sizeof(float));
            }
            Bpack += NR;
        }
    }
}

// computes C += Apack * Bpack for a 6x16 tile over k = 0..kc-1
// if accumulate is true, loads existing C first; otherwise starts from 0
inline void micro_kernel_6x16(int kc,
                              const float* Apack,
                              const float* Bpack,
                              float* C, int ldc,
                              bool accumulate) {
    __m256 c00, c01, c10, c11, c20, c21;
    __m256 c30, c31, c40, c41, c50, c51;

    if (accumulate) {
        c00 = _mm256_loadu_ps(C + 0 * ldc + 0);
        c01 = _mm256_loadu_ps(C + 0 * ldc + 8);
        c10 = _mm256_loadu_ps(C + 1 * ldc + 0);
        c11 = _mm256_loadu_ps(C + 1 * ldc + 8);
        c20 = _mm256_loadu_ps(C + 2 * ldc + 0);
        c21 = _mm256_loadu_ps(C + 2 * ldc + 8);
        c30 = _mm256_loadu_ps(C + 3 * ldc + 0);
        c31 = _mm256_loadu_ps(C + 3 * ldc + 8);
        c40 = _mm256_loadu_ps(C + 4 * ldc + 0);
        c41 = _mm256_loadu_ps(C + 4 * ldc + 8);
        c50 = _mm256_loadu_ps(C + 5 * ldc + 0);
        c51 = _mm256_loadu_ps(C + 5 * ldc + 8);
    } else {
        c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
        c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
        c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
        c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
        c40 = _mm256_setzero_ps(); c41 = _mm256_setzero_ps();
        c50 = _mm256_setzero_ps(); c51 = _mm256_setzero_ps();
    }

    for (int k = 0; k < kc; ++k) {
        const __m256 b0 = _mm256_load_ps(Bpack + 0);
        const __m256 b1 = _mm256_load_ps(Bpack + 8);

        __m256 a;
        a = _mm256_broadcast_ss(Apack + 0);
        c00 = _mm256_fmadd_ps(a, b0, c00);
        c01 = _mm256_fmadd_ps(a, b1, c01);

        a = _mm256_broadcast_ss(Apack + 1);
        c10 = _mm256_fmadd_ps(a, b0, c10);
        c11 = _mm256_fmadd_ps(a, b1, c11);

        a = _mm256_broadcast_ss(Apack + 2);
        c20 = _mm256_fmadd_ps(a, b0, c20);
        c21 = _mm256_fmadd_ps(a, b1, c21);

        a = _mm256_broadcast_ss(Apack + 3);
        c30 = _mm256_fmadd_ps(a, b0, c30);
        c31 = _mm256_fmadd_ps(a, b1, c31);

        a = _mm256_broadcast_ss(Apack + 4);
        c40 = _mm256_fmadd_ps(a, b0, c40);
        c41 = _mm256_fmadd_ps(a, b1, c41);

        a = _mm256_broadcast_ss(Apack + 5);
        c50 = _mm256_fmadd_ps(a, b0, c50);
        c51 = _mm256_fmadd_ps(a, b1, c51);

        Apack += MR;
        Bpack += NR;
    }

    _mm256_storeu_ps(C + 0 * ldc + 0, c00);
    _mm256_storeu_ps(C + 0 * ldc + 8, c01);
    _mm256_storeu_ps(C + 1 * ldc + 0, c10);
    _mm256_storeu_ps(C + 1 * ldc + 8, c11);
    _mm256_storeu_ps(C + 2 * ldc + 0, c20);
    _mm256_storeu_ps(C + 2 * ldc + 8, c21);
    _mm256_storeu_ps(C + 3 * ldc + 0, c30);
    _mm256_storeu_ps(C + 3 * ldc + 8, c31);
    _mm256_storeu_ps(C + 4 * ldc + 0, c40);
    _mm256_storeu_ps(C + 4 * ldc + 8, c41);
    _mm256_storeu_ps(C + 5 * ldc + 0, c50);
    _mm256_storeu_ps(C + 5 * ldc + 8, c51);
}

}  // namespace

void gemm_avx2(int M, int N, int K,
               const float* A, int lda,
               const float* B, int ldb,
               float* C, int ldc) {
    AlignedBuffer Apack(static_cast<size_t>(MC) * KC);
    AlignedBuffer Bpack(static_cast<size_t>(KC) * NC);

    for (int jc = 0; jc < N; jc += NC) {
        const int nc = std::min(NC, N - jc);

        for (int pc = 0; pc < K; pc += KC) {
            const int kc = std::min(KC, K - pc);
            const bool accumulate = (pc > 0);

            pack_B(kc, nc, B + pc * ldb + jc, ldb, Bpack.ptr);

            for (int ic = 0; ic < M; ic += MC) {
                const int mc = std::min(MC, M - ic);

                pack_A(mc, kc, A + ic * lda + pc, lda, Apack.ptr);

                for (int jr = 0; jr < nc; jr += NR) {
                    const int nr = std::min(NR, nc - jr);
                    const float* b_panel = Bpack.ptr + jr * kc;

                    for (int ir = 0; ir < mc; ir += MR) {
                        const int mr = std::min(MR, mc - ir);
                        const float* a_panel = Apack.ptr + ir * kc;
                        float* c_tile = C + (ic + ir) * ldc + (jc + jr);

                        if (mr == MR && nr == NR) {
                            micro_kernel_6x16(kc, a_panel, b_panel, c_tile, ldc, accumulate);
                        } else {
                            alignas(32) float c_tmp[MR * NR] = {0.0f};
                            micro_kernel_6x16(kc, a_panel, b_panel, c_tmp, NR, false);
                            for (int r = 0; r < mr; ++r) {
                                for (int c = 0; c < nr; ++c) {
                                    if (accumulate) {
                                        c_tile[r * ldc + c] += c_tmp[r * NR + c];
                                    } else {
                                        c_tile[r * ldc + c] = c_tmp[r * NR + c];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
