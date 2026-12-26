# CPU GEMM Optimization (C++17) & Single-Head Self-Attention
# Fast-ish Matrix Multiply in C++ (and Self-Attention on top)
Progressive single-precision (`float32`, row-major) matrix multiplication (`C = A × B`) in C++17 — from a textbook naive loop to a packed BLIS-style **AVX2/FMA `6×16` micro-kernel** with **OpenMP** — followed by a single-head scaled dot-product self-attention layer verified against PyTorch.
## Why did I even build this?
- **788× speedup** on `1024×1024×1024` vs naive (`0.665` → **`523.691 GFLOP/s`**, `3230.9 ms` → **`4.101 ms`**)
- **~110% of `OpenBLAS 0.3.34` (1T)** on `512³` and `1024³`, **95.5%** on `2048³`
- **99.5% of `OpenBLAS 0.3.34` (12T)** on `1024³`, **78.9%** on `2048³`
- **Max error ≤ `1.490e-07`** vs `torch.nn.functional.scaled_dot_product_attention`
I'm prepping for low-level / systems software roles (specifically AMD) and realized I kept calling `A @ B` in Python without actually *knowing* what happens on the CPU when you do that. Everyone says "use SIMD" and "cache locality matters", so I spent a week writing FP32 matrix multiply from scratch in C++17 to actually watch the numbers move on my laptop.
---
At the end I wired it into a single-head self-attention layer and checked it against PyTorch, mostly to see how a real ML workload spends its time (spoiler: scalar softmax eats way more time than I expected).
## Hardware & Software Environment
It's not trying to replace OpenBLAS — it's just me learning how registers, caches, packing, and threads actually behave.
Verified via `lscpu`, `g++ --version`, `cmake --version`, and `numpy.show_config()`:
- **CPU:** AMD Ryzen AI 9 HX 370 w/ Radeon 890M (12 physical cores / 24 logical threads, Zen 5 + Zen 5c hybrid)
- **Caches:** 576 KiB L1d (12 × **48 KiB/core**) · 12 MiB L2 (12 × **1 MiB/core**) · **16 MiB** L3 (shared)
- **ISA flags used:** `avx2`, `fma` (CPU also supports `avx512f`, `avx512_bf16`, `avx512_vnni`)
- **Compiler / OS:** GCC `13.3.0`, CMake `3.28.3`, Ubuntu 24.04 (WSL2)
- **Reference libraries:** NumPy `2.5.2` (`scipy-openblas 0.3.34.0.0`, `DYNAMIC_ARCH`), PyTorch `2.13.0+cu130`
---
## Benchmark Methodology
## What it's running on
- Row-major `float32` matrices, leading dimensions `lda`, `ldb`, `ldc`.
- Compiler flags: `-O3 -Wall -Wextra -Wpedantic`; **`-mavx2 -mfma` enabled only on `src/gemm_avx2.cpp` and `src/gemm_omp.cpp`** so baseline kernels stay unchanged.
- Timing: `std::chrono::steady_clock` (C++) / `time.perf_counter` (Python), **`warmup = 2`, `trials = 7`, median reported**.
- FLOP count: $2 M N K$.
- *Fairness note:* C++ uses `std::mt19937(42)` while `bench_openblas.py` uses NumPy's `default_rng(42)` (PCG64) — both uniform `[-1, 1]` float32, same matrix shapes and flop counts.
- **Laptop CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads — 4 Zen 5 + 8 Zen 5c)
- **Caches (`lscpu`):** 48 KiB L1d/core · 1 MiB L2/core · 16 MiB L3 shared
- **ISA flags:** `avx2`, `fma` (it also has `avx512f`, didn't touch it yet)
- **Setup:** Ubuntu 24.04 on WSL2, `g++ 13.3.0`, CMake `3.28.3`
- **Checked against:** NumPy `2.5.2` (OpenBLAS `0.3.34.0.0`), PyTorch `2.13.0+cu130`
Compiled with `-O3 -Wall -Wextra -Wpedantic`. Only `gemm_avx2.cpp` and `gemm_omp.cpp` get `-mavx2 -mfma` so the older baselines stay fair. Every benchmark runs 2 warm-ups + 7 trials and takes the median.
---
