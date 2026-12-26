# CPU GEMM Optimization (C++17) & Single-Head Self-Attention

Progressive single-precision (`float32`, row-major) matrix multiplication (`C = A × B`) in C++17 — from a textbook naive loop to a packed BLIS-style **AVX2/FMA `6×16` micro-kernel** with **OpenMP** — followed by a single-head scaled dot-product self-attention layer verified against PyTorch.

- **788× speedup** on `1024×1024×1024` vs naive (`0.665` → **`523.691 GFLOP/s`**, `3230.9 ms` → **`4.101 ms`**)
- **~110% of `OpenBLAS 0.3.34` (1T)** on `512³` and `1024³`, **95.5%** on `2048³`
- **99.5% of `OpenBLAS 0.3.34` (12T)** on `1024³`, **78.9%** on `2048³`
- **Max error ≤ `1.490e-07`** vs `torch.nn.functional.scaled_dot_product_attention`

---

## Hardware & Software Environment

Verified via `lscpu`, `g++ --version`, `cmake --version`, and `numpy.show_config()`:

- **CPU:** AMD Ryzen AI 9 HX 370 w/ Radeon 890M (12 physical cores / 24 logical threads, Zen 5 + Zen 5c hybrid)
- **Caches:** 576 KiB L1d (12 × **48 KiB/core**) · 12 MiB L2 (12 × **1 MiB/core**) · **16 MiB** L3 (shared)
- **ISA flags used:** `avx2`, `fma` (CPU also supports `avx512f`, `avx512_bf16`, `avx512_vnni`)
- **Compiler / OS:** GCC `13.3.0`, CMake `3.28.3`, Ubuntu 24.04 (WSL2)
- **Reference libraries:** NumPy `2.5.2` (`scipy-openblas 0.3.34.0.0`, `DYNAMIC_ARCH`), PyTorch `2.13.0+cu130`

---

## Benchmark Methodology

- Row-major `float32` matrices, leading dimensions `lda`, `ldb`, `ldc`.
- Compiler flags: `-O3 -Wall -Wextra -Wpedantic`; **`-mavx2 -mfma` enabled only on `src/gemm_avx2.cpp` and `src/gemm_omp.cpp`** so baseline kernels stay unchanged.
- Timing: `std::chrono::steady_clock` (C++) / `time.perf_counter` (Python), **`warmup = 2`, `trials = 7`, median reported**.
- FLOP count: $2 M N K$.
- *Fairness note:* C++ uses `std::mt19937(42)` while `bench_openblas.py` uses NumPy's `default_rng(42)` (PCG64) — both uniform `[-1, 1]` float32, same matrix shapes and flop counts.

---

## Results

### 1. GEMM Optimization Progression (GFLOP/s)

| Kernel | Threads | `256³` | `512³` | `1024³` | `2048³` |
|---|---:|---:|---:|---:|---:|
| `naive` (`i-j-k`) | 1 | 2.793 | 2.076 | 0.665* | — |
| `blocked` (`64×64×64`, unpacked) | 1 | 25.632 | 26.911 | 26.625 | — |
| `ikj` (loop reorder) | 1 | 35.087 | 30.717 | 29.266 | — |
| `avx2` (`6×16` packed BLIS) | 1 | **123.006** | **145.547** | **143.253** | 139.576 |
| `OpenBLAS 0.3.34` | 1 | — | 131.224 | 130.407 | **146.077** |
| `omp` (`6×16` packed BLIS) | 12 | — | — | 481.080 | 467.542 |
| `omp` (`6×16` packed BLIS) | 24 | — | — | **523.691** | 504.285 |
| `OpenBLAS 0.3.34` | 12 | — | **740.734** | 483.462 | **592.857** |

*\*From Step 2 run (`3230.918 ms`).*

![GEMM Progression](docs/gemm_progression.png)

### 2. OpenMP Thread Scaling (`src/gemm_omp.cpp`)

| Threads | `1024³` (ms / GFLOP/s) | Speedup vs 1T | Efficiency | `2048³` (ms / GFLOP/s) | Speedup vs 1T | Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15.010 / 143.070 | 1.00× | 100% | 124.198 / 138.327 | 1.00× | 100% |
| 2 | 8.696 / 246.964 | 1.73× | 86% | 74.395 / 230.926 | 1.67× | 84% |
| 4 | 5.851 / 367.012 | 2.57× | 64% | 42.225 / 406.867 | 2.94× | 74% |
| 8 | 5.246 / 409.330 | 2.86× | 36% | 40.257 / 426.752 | 3.09× | 39% |
| 12 | 4.464 / 481.080 | 3.36× | 28% | 36.745 / 467.542 | 3.38× | 28% |
| 24 | 4.101 / 523.691 | 3.66× | 15% | 34.068 / 504.285 | 3.65× | 15% |

![Thread Scaling](docs/thread_scaling.png)

### 3. Single-Head Self-Attention (`OMP_NUM_THREADS=12`)

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d}}\right) V$$

Verified against `torch.nn.functional.scaled_dot_product_attention` across 7 shapes (`1×1` to `512×128`), max abs error **`1.490e-07`**.

| Shape | Total | `transpose K` | `QKᵀ` GEMM | `softmax` | `PV` GEMM |
|---:|---:|---:|---:|---:|---:|
| `S=512, d=64` | **0.430 ms** | 0.025 ms (6%) | 0.142 ms (33%) | **0.119 ms (28%)** | 0.141 ms (33%) |
| `S=1024, d=64` | **1.738 ms** | 0.073 ms (4%) | 0.608 ms (35%) | **0.460 ms (26%)** | 0.638 ms (37%) |
| `S=1024, d=128` | **2.144 ms** | 0.125 ms (6%) | 0.693 ms (32%) | **0.485 ms (23%)** | 0.840 ms (39%) |

![Attention Breakdown](docs/attention_breakdown.png)

---

## Key Engineering Insights

1. **Why naive `i-j-k` collapsed 3.8× from `256³` to `1024³`:** `B[k * ldb + j]` walks by a **4 KiB power-of-2 stride** at `N=1024`, wasting 15/16 floats per 64-byte cache line and aliasing onto the same L1d sets.
2. **Why naive 3D blocking lost to `ikj` (`-5%` to `-27%`):** On a CPU with **1 MiB L2/core**, `ikj`'s contiguous `N`-wide inner loop hits great prefetching and GCC auto-vectorization. Without register blocking or packing, `64×64×64` adds loop/branch overhead, reloads `C` on every `kk` tile, and still pays the 4 KiB stride in `B`.
3. **Why the `6×16` AVX2/FMA micro-kernel hit ~90% of single-core peak (`145.5 GFLOP/s`):**
   - **12 YMM** accumulator registers hold the `6×16` tile of `C` across the entire `k` loop (zero `C` traffic in the inner loop).
   - **2 YMM** registers hold `B` + **1 YMM** register holds broadcast `A` → **15 / 16 YMM registers**, zero spilling, 12 FMAs (192 FLOPs) per `k` step.
   - BLIS blocking matches the hardware hierarchy: `B` micro-panel (`256×16×4 B = 16 KiB`) fits in **48 KiB L1d**; `A` macro-panel (`96×256×4 B = 96 KiB`) and `B` macro-panel (`256×512×4 B = 512 KiB`) fit in **1 MiB L2 / 16 MiB L3**.
4. **Why OpenMP scaling flattened after 4 threads (28% efficiency at 12T):**
   - `schedule(dynamic, 1)` creates work-queue contention across tiny `6×16` micro-panels and reduces L1/L2 locality on shared `Apack`/`Bpack`.
   - 3 barriers per `(jc, pc, ic)` macro-panel = **~2,112 barriers** at `2048³`.
   - Hybrid Zen 5 (4 cores) + Zen 5c (8 cores) and laptop TDP throttling lower all-core AVX2 clocks relative to 1–4 core boost.
5. **Why softmax takes 23–28% of attention latency:** Although only $O(S^2)$ work, it makes 3 memory passes over the $S \times S$ score matrix using scalar `std::exp()` — the exact bottleneck FlashAttention eliminates via tiling/fusion.

---

## Profiling Note

`perf` was not installed in the WSL2 environment (`linux-tools-common`). Hardware PMC profiling (IPC, L1d/LLC misses) can be collected on native Windows using **AMD uProf** (directly supporting Zen 5 hardware counters) or in WSL with `perf` where supported by the host kernel.

---

## Build, Test & Reproduce

```bash
# Configure & build
cmake -S . -B build_wsl
cmake --build build_wsl -j

# Correctness tests (NumPy + PyTorch SDPA)
OMP_NUM_THREADS=12 python3 tests/verify_numpy.py build_wsl/dump_gemm
OMP_NUM_THREADS=12 python3 tests/verify_pytorch.py build_wsl/dump_attention

# Benchmarks
./build_wsl/bench_gemm all 512 512 512
OMP_NUM_THREADS=12 ./build_wsl/bench_gemm omp 1024 1024 1024
OMP_NUM_THREADS=12 ./build_wsl/bench_attention 1024 128

# OpenBLAS comparison
OPENBLAS_NUM_THREADS=12 OMP_NUM_THREADS=12 python3 tests/bench_openblas.py

# Regenerate charts into docs/
python3 scripts/plot_results.py
```

---

## Future Work

- **Fix the `2048³` multi-thread gap vs OpenBLAS (~27%):** parallelize the `ic` loop with thread-private `Apack` and `schedule(static)` to cut barriers and preserve L2 locality.
- **AVX-512 micro-kernel (`16×12` or `32×6`):** leverage the Ryzen AI 9 HX 370's native `avx512f` (32 ZMM registers × 16 floats).
- **Vectorized softmax / fused attention:** replace scalar `std::exp` with fast AVX2 polynomial exp approximation, or tile `QK^T` + online softmax + `PV` (FlashAttention-style).
- **AMD uProf hardware counter analysis:** measure L1d/L2 miss rates, IPC, and core frequency under 1T vs 12T load.
