import math
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    print("PyTorch is not installed in this Python environment.")
    print("Install CPU PyTorch with: pip install torch --index-url https://download.pytorch.org/whl/cpu")
    sys.exit(2)

if len(sys.argv) < 2:
    print("Usage: python verify_pytorch.py <path-to-dump_attention>")
    sys.exit(1)

exe = sys.argv[1]
torch.manual_seed(123)

shapes = [
    (1, 1),
    (7, 13),
    (37, 53),
    (64, 64),
    (128, 64),
    (256, 64),
    (512, 128),
]

all_ok = True
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    for S, d in shapes:
        Q = torch.empty(S, d, dtype=torch.float32).uniform_(-1.0, 1.0)
        K = torch.empty(S, d, dtype=torch.float32).uniform_(-1.0, 1.0)
        V = torch.empty(S, d, dtype=torch.float32).uniform_(-1.0, 1.0)

        # PyTorch SDPA reference (expects 3D/4D: [batch, seq, dim])
        ref = F.scaled_dot_product_attention(
            Q.unsqueeze(0), K.unsqueeze(0), V.unsqueeze(0)
        ).squeeze(0).numpy()

        q_path = td / "Q.bin"
        k_path = td / "K.bin"
        v_path = td / "V.bin"
        o_path = td / "O.bin"
        Q.numpy().tofile(q_path)
        K.numpy().tofile(k_path)
        V.numpy().tofile(v_path)

        subprocess.run(
            [exe, str(S), str(d), str(q_path), str(k_path), str(v_path), str(o_path)],
            check=True,
        )
        got = np.fromfile(o_path, dtype=np.float32).reshape(S, d)

        max_abs = float(np.max(np.abs(got - ref)))
        ok = np.allclose(got, ref, rtol=1e-4, atol=1e-5)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] S={S:3d} d={d:3d}  max_abs_err={max_abs:.3e}")
        all_ok = all_ok and ok

if not all_ok:
    sys.exit(1)
print(f"All PyTorch attention tests passed (torch {torch.__version__}).")
