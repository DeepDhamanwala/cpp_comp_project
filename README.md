# Fast-ish Matrix Multiply in C++ (and Self-Attention on top)

## Why did I even build this?

I'm prepping for low-level / systems software roles (specifically AMD) and realized I kept calling `A @ B` in Python without actually *knowing* what happens on the CPU when you do that. Everyone says "use SIMD" and "cache locality matters", so I spent a week writing FP32 matrix multiply from scratch in C++17 to actually watch the numbers move on my laptop.

At the end I wired it into a single-head self-attention layer and checked it against PyTorch, mostly to see how a real ML workload spends its time (spoiler: scalar softmax eats way more time than I expected).

It's not trying to replace OpenBLAS — it's just me learning how registers, caches, packing, and threads actually behave.

---

## What it's running on

- **Laptop CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads — 4 Zen 5 + 8 Zen 5c)
- **Caches (`lscpu`):** 48 KiB L1d/core · 1 MiB L2/core · 16 MiB L3 shared
- **ISA flags:** `avx2`, `fma` (it also has `avx512f`, didn't touch it yet)
- **Setup:** Ubuntu 24.04 on WSL2, `g++ 13.3.0`, CMake `3.28.3`
- **Checked against:** NumPy `2.5.2` (OpenBLAS `0.3.34.0.0`), PyTorch `2.13.0+cu130`

Compiled with `-O3 -Wall -Wextra -Wpedantic`. Only `gemm_avx2.cpp` and `gemm_omp.cpp` get `-mavx2 -mfma` so the older baselines stay fair. Every benchmark runs 2 warm-ups + 7 trials and takes the median.

---

## How it went (1024×1024×1024)

| Version | Threads | `256³` | `512³` | `1024³` | `2048³` |
|---|---:|---:|---:|---:|---:|
| `naive` (`i-j-k`) | 1 | 2.793 | 2.076 | 0.665 | — |
| `blocked` (`64×64×64`) | 1 | 25.632 | 26.911 | 26.625 | — |
| `ikj` (just swapped two loops) | 1 | 35.087 | 30.717 | 29.266 | — |
| `avx2` (`6×16` packed) | 1 | 123.006 | **145.547** | **143.253** | 139.576 |
| OpenBLAS `0.3.34` | 1 | — | 131.224 | 130.407 | **146.077** |
| `omp` (`6×16` packed) | 12 | — | — | 481.080 | 467.542 |
| `omp` (`6×16` packed) | 24 | — | — | **523.691** | 504.285 |
| OpenBLAS `0.3.34` | 12 | — | **740.734** | 483.462 | **592.857** |

*(Numbers are GFLOP/s = `2*M*N*K / time`. `naive` at `1024³` took ~3.23 seconds per run so I didn't re-run it after Step 2.)*

![GEMM Progression](docs/gemm_progression.png)

### Stuff that surprised me

1. **Swapping `j` and `k` gave a ~40× jump at `1024³`.** In the naive `i-j-k` loop, `B[k*ldb + j]` jumps 4 KiB every iteration, so it trashes the cache line for a single float. Just putting `j` innermost made it contiguous and let GCC auto-vectorize.
2. **My first cache-blocking attempt was actually *slower* than `ikj`!** At `512³`, `blocked` got `26.9 GFLOP/s` vs `ikj`'s `30.7`. Turns out 1 MiB of L2 per core is pretty forgiving for `ikj`, while chopping the inner loop into 64-element chunks with `std::min` bounds and no packing just added overhead.
3. **Writing the `6×16` AVX2/FMA micro-kernel with packing is what actually unlocked it.** It keeps 12 YMM registers as accumulators for `C`, 2 for `B`, and 1 for broadcasting `A` (15 out of 16 registers), and packs `A`/`B` into contiguous aligned buffers so the inner loop doesn't jump around memory. Single-threaded hit **145.5 GFLOP/s** — actually slightly ahead of NumPy's OpenBLAS at `512³` and `1024³`.

---

## OpenMP scaling (and where it fell short)

| Threads | `1024³` (ms / GFLOP/s) | Speedup | `2048³` (ms / GFLOP/s) | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 15.010 / 143.070 | 1.00× | 124.198 / 138.327 | 1.00× |
| 2 | 8.696 / 246.964 | 1.73× | 74.395 / 230.926 | 1.67× |
| 4 | 5.851 / 367.012 | 2.57× | 42.225 / 406.867 | 2.94× |
| 8 | 5.246 / 409.330 | 2.86× | 40.257 / 426.752 | 3.09× |
| 12 | 4.464 / 481.080 | 3.36× | 36.745 / 467.542 | 3.38× |
| 24 | 4.101 / 523.691 | 3.66× | 34.068 / 504.285 | 3.65× |

![Thread Scaling](docs/thread_scaling.png)

Honestly, the scaling after 4 threads is kinda rough (~3.4× on 12 physical cores). At `2048³`, OpenBLAS pulls ahead (`592.9` vs `467.5 GFLOP/s`). My best guess: I used `schedule(dynamic, 1)` on tiny `6×16` tiles with barriers inside every macro-panel loop, so threads spend a bunch of time waiting/fighting over the work queue instead of keeping data hot in L2 — plus the Zen 5 / Zen 5c mix and laptop power limits.

---

## Single-head self-attention vs PyTorch

Implemented `softmax((Q @ K^T) / sqrt(d)) @ V` using my `gemm_omp` kernel and a plain 3-pass row softmax (`max` subtracted so `expf` doesn't blow up). Checked against `torch.nn.functional.scaled_dot_product_attention` on 7 shapes from `1×1` to `512×128` — max abs error was **`1.490e-07`**.

| Shape | Total | `transpose K` | `QKᵀ` | `softmax` | `PV` |
|---:|---:|---:|---:|---:|---:|
| `S=512, d=64` | 0.430 ms | 0.025 ms | 0.142 ms | 0.119 ms (28%) | 0.141 ms |
| `S=1024, d=64` | 1.738 ms | 0.073 ms | 0.608 ms | 0.460 ms (26%) | 0.638 ms |
| `S=1024, d=128` | 2.144 ms | 0.125 ms | 0.693 ms | 0.485 ms (23%) | 0.840 ms |

![Attention Breakdown](docs/attention_breakdown.png)

Softmax is eating ~25% of the whole runtime even though it's way fewer FLOPs than the matmuls. Now FlashAttention makes a lot more sense to me.

---

## Notes / Limitations

- `perf` wasn't installed in my WSL2 setup so I didn't pull hardware counter numbers (L1/LLC misses, IPC) yet. Plan is to run AMD uProf on the Windows side when I revisit this.
- In `bench_openblas.py` NumPy uses `default_rng(42)` while the C++ harness uses `std::mt19937(42)` — different random floats, same sizes and distributions, so checksums won't match between those two scripts (correctness is checked separately in `verify_numpy.py` and `verify_pytorch.py` on the exact same arrays).

---

## How to run it

```bash
cmake -S . -B build_wsl
cmake --build build_wsl -j

# correctness
OMP_NUM_THREADS=12 python3 tests/verify_numpy.py build_wsl/dump_gemm
OMP_NUM_THREADS=12 python3 tests/verify_pytorch.py build_wsl/dump_attention

# benchmarks
./build_wsl/bench_gemm all 512 512 512
OMP_NUM_THREADS=12 ./build_wsl/bench_gemm omp 1024 1024 1024
OMP_NUM_THREADS=12 ./build_wsl/bench_attention 1024 128

# OpenBLAS comparison + charts
OPENBLAS_NUM_THREADS=12 OMP_NUM_THREADS=12 python3 tests/bench_openblas.py
python3 scripts/plot_results.py
```

## If I keep poking at this

- Fix the OpenMP loop (`schedule(static)` over `ic` with per-thread `Apack`) to see if I can catch OpenBLAS at `2048³`
- Try an AVX-512 micro-kernel since this CPU supports it
- Vectorize softmax instead of calling scalar `std::exp`
- Actually profile it with AMD uProf on Windows
