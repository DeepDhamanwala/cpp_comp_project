import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

if len(sys.argv) < 2:
    print("Usage: python verify_numpy.py <path-to-dump_gemm> [kernels...]")
    sys.exit(1)

exe = sys.argv[1]
kernels = sys.argv[2:] if len(sys.argv) > 2 else ["naive", "ikj", "blocked", "avx2", "omp"]
rng = np.random.default_rng(123)

shapes = [
    (1, 1, 1),
    (7, 13, 5),
    (37, 53, 29),
    (64, 64, 64),
    (65, 65, 65),
    (128, 256, 64),
    (256, 256, 256),
    (513, 515, 257),
]

all_ok = True
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    for kernel in kernels:
        print(f"=== Kernel: {kernel} ===")
        for M, N, K in shapes:
            A = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)
            B = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float32)
            ref = A @ B

            a_path = td / "A.bin"
            b_path = td / "B.bin"
            c_path = td / "C.bin"
            A.tofile(a_path)
            B.tofile(b_path)

            subprocess.run(
                [exe, kernel, str(M), str(N), str(K), str(a_path), str(b_path), str(c_path)],
                check=True,
            )
            got = np.fromfile(c_path, dtype=np.float32).reshape(M, N)

            max_abs = float(np.max(np.abs(got - ref)))
            ok = np.allclose(got, ref, rtol=1e-4, atol=1e-5)
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] M={M:3d} N={N:3d} K={K:3d}  max_abs_err={max_abs:.3e}")
            all_ok = all_ok and ok

if not all_ok:
    sys.exit(1)
print("All correctness tests passed.")
