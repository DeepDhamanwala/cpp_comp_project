import os
import sys
import time
import numpy as np

def bench_size(M, N, K, warmup=2, trials=7):
    rng = np.random.default_rng(42)
    A = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)
    B = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float32)

    for _ in range(warmup):
        C = A @ B

    times_ms = []
    for _ in range(trials):
        t0 = time.perf_counter()
        C = A @ B
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    med_ms = float(np.median(times_ms))
    gflops = (2.0 * M * N * K) / (med_ms * 1e6)
    print(f"numpy/blas  M={M} N={N} K={K}  warmup={warmup} trials={trials}  median={med_ms:.3f} ms  {gflops:.3f} GFLOP/s  checksum={float(np.sum(C, dtype=np.float64)):.3f}")

if __name__ == "__main__":
    print("Threads env:",
          "OPENBLAS_NUM_THREADS=" + os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
          "OMP_NUM_THREADS=" + os.environ.get("OMP_NUM_THREADS", "unset"))
    if "--info" in sys.argv:
        np.show_config()
    sizes = [512, 1024, 2048]
    for s in sizes:
        bench_size(s, s, s)
