#include "gemm.hpp"
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int MR = 6;
constexpr int NR = 16;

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

inline void pack_A_panel(int mr, int kc, const float* A, int lda, float* dst) {
    for (int k = 0; k < kc; ++k) {
        for (int r = 0; r < mr; ++r) {
            dst[r] = A[r * lda + k];
        }
        for (int r = mr; r < MR; ++r) {
            dst[r] = 0.0f;
        }
        dst += MR;
    }
}

inline void pack_B_panel(int kc, int nr, const float* B, int ldb, float* dst) {
    for (int k = 0; k < kc; ++k) {
        const float* src = B + k * ldb;
        std::memcpy(dst, src, static_cast<size_t>(nr) * sizeof(float));
        if (nr < NR) {
            std::memset(dst + nr, 0, static_cast<size_t>(NR - nr) * sizeof(float));
        }
        dst += NR;
    }
}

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

void gemm_omp(int M, int N, int K,
              const float* A, int lda,
              const float* B, int ldb,
              float* C, int ldc) {
    AlignedBuffer Apack(static_cast<size_t>(MC) * KC);
    AlignedBuffer Bpack(static_cast<size_t>(KC) * NC);

    // parallel region avoids spawning/joining threads per macro panel
    #pragma omp parallel
    {
        for (int jc = 0; jc < N; jc += NC) {
            const int nc = std::min(NC, N - jc);

            for (int pc = 0; pc < K; pc += KC) {
                const int kc = std::min(KC, K - pc);
                const bool accumulate = (pc > 0);

                // parallel pack of B into disjoint NR-wide strips (512 KiB max -> shared L3).
                #pragma omp for schedule(static)
                for (int jr = 0; jr < nc; jr += NR) {
                    const int nr = std::min(NR, nc - jr);
                    pack_B_panel(kc, nr, B + pc * ldb + (jc + jr), ldb, Bpack.ptr + jr * kc);
                }

                for (int ic = 0; ic < M; ic += MC) {
                    const int mc = std::min(MC, M - ic);

                    // parallel pack of A into disjoint MR-wide strips (96 KiB max).
                    #pragma omp for schedule(static)
                    for (int ir = 0; ir < mc; ir += MR) {
                        const int mr = std::min(MR, mc - ir);
                        pack_A_panel(mr, kc, A + (ic + ir) * lda + pc, lda, Apack.ptr + ir * kc);
                    }

                    // every (ir, jr) owns a disjoint MR x NR tile of C -> no races, no false sharing
                    // dynamic schedule helps balance Zen 5 + Zen 5c hybrid cores, this is acc to my processor ryzen 9 ai hx 370
                    #pragma omp for collapse(2) schedule(dynamic, 1)
                    for (int ir = 0; ir < mc; ir += MR) {
                        for (int jr = 0; jr < nc; jr += NR) {
                            const int mr = std::min(MR, mc - ir);
                            const int nr = std::min(NR, nc - jr);
                            const float* a_panel = Apack.ptr + ir * kc;
                            const float* b_panel = Bpack.ptr + jr * kc;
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
}
