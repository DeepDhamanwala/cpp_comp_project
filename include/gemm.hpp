#pragma once

// Computes C = A * B for row-major float32 matrices.
// A: M x K (leading dimension lda >= K)
// B: K x N (leading dimension ldb >= N)
// C: M x N (leading dimension ldc >= N)
// Overwrites C.

void gemm_naive(int M, int N, int K,
                const float* A, int lda,
                const float* B, int ldb,
                float* C, int ldc);

void gemm_ikj(int M, int N, int K,
              const float* A, int lda,
              const float* B, int ldb,
              float* C, int ldc);

void gemm_blocked(int M, int N, int K,
                  const float* A, int lda,
                  const float* B, int ldb,
                  float* C, int ldc);

void gemm_avx2(int M, int N, int K,
               const float* A, int lda,
               const float* B, int ldb,
               float* C, int ldc);

void gemm_omp(int M, int N, int K,
              const float* A, int lda,
              const float* B, int ldb,
              float* C, int ldc);
