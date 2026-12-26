"""Generate benchmark charts from the exact measured results in this project."""
from pathlib import Path
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib is not installed. Install with: pip install matplotlib")
    raise SystemExit(1)

OUT_DIR = Path(__file__).resolve().parent.parent / "docs"
OUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
})

# 1. Optimization progression at 1024x1024x1024 (exact measured GFLOP/s)
labels = [
    "naive\n(Step 2)",
    "blocked\n64³ (1T)",
    "ikj\n(1T)",
    "OpenBLAS\n0.3.34 (1T)",
    "avx2 6×16\npacked (1T)",
    "OpenBLAS\n0.3.34 (12T)",
    "omp 6×16\n(12T)",
    "omp 6×16\n(24T)",
]
gflops_1024 = [0.665, 26.625, 29.266, 130.407, 143.253, 483.462, 481.080, 523.691]
colors = ["#9aa0a6", "#7aa6c2", "#4c8cb5", "#f2a65a", "#2b6cb0", "#e07a5f", "#2f855a", "#22543d"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(labels, gflops_1024, color=colors, edgecolor="black", linewidth=0.6)
ax.set_yscale("log")
ax.set_ylim(0.3, 1200)
ax.set_ylabel("Throughput (GFLOP/s, log scale)")
ax.set_title("FP32 GEMM Progression — 1024×1024×1024 (AMD Ryzen AI 9 HX 370)")
for bar, val in zip(bars, gflops_1024):
    ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:.1f}",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold")
plt.tight_layout()
fig.savefig(OUT_DIR / "gemm_progression.png")
plt.close(fig)

# 2. OpenMP thread scaling (exact measured GFLOP/s)
threads = [1, 2, 4, 8, 12, 24]
omp_1024 = [143.070, 246.964, 367.012, 409.330, 481.080, 523.691]
omp_2048 = [138.327, 230.926, 406.867, 426.752, 467.542, 504.285]

fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(threads, omp_1024, "o-", linewidth=2, color="#2f855a", label="Our omp 1024³")
ax.plot(threads, omp_2048, "s-", linewidth=2, color="#2b6cb0", label="Our omp 2048³")
ax.axhline(483.462, linestyle="--", color="#2f855a", alpha=0.6, label="OpenBLAS 12T 1024³ (483.5)")
ax.axhline(592.857, linestyle="--", color="#2b6cb0", alpha=0.6, label="OpenBLAS 12T 2048³ (592.9)")
ax.set_xticks(threads)
ax.set_xlabel("Threads (OMP_NUM_THREADS)")
ax.set_ylabel("Throughput (GFLOP/s)")
ax.set_title("OpenMP Scaling vs OpenBLAS 0.3.34 (12 Cores / 24 Threads, Zen 5 + 5c)")
ax.legend(loc="lower right", fontsize=8.5)
plt.tight_layout()
fig.savefig(OUT_DIR / "thread_scaling.png")
plt.close(fig)

# 3. Single-head self-attention latency breakdown (exact measured ms, 12T)
configs = ["S=512, d=64", "S=1024, d=64", "S=1024, d=128"]
tr = np.array([0.025, 0.073, 0.125])
qk = np.array([0.142, 0.608, 0.693])
sm = np.array([0.119, 0.460, 0.485])
pv = np.array([0.141, 0.638, 0.840])
totals = [0.430, 1.738, 2.144]

fig, ax = plt.subplots(figsize=(8, 4.6))
x = np.arange(len(configs))
ax.bar(x, tr, label="transpose K", color="#9aa0a6")
ax.bar(x, qk, bottom=tr, label="QKᵀ GEMM", color="#2b6cb0")
ax.bar(x, sm, bottom=tr + qk, label="softmax (scalar exp)", color="#e07a5f")
ax.bar(x, pv, bottom=tr + qk + sm, label="PV GEMM", color="#2f855a")
for i, tot in enumerate(totals):
    ax.text(i, tot + 0.05, f"{tot:.3f} ms", ha="center", va="bottom", fontweight="bold", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(configs)
ax.set_ylabel("Median Latency (ms)")
ax.set_title("Single-Head Self-Attention Breakdown (12 Threads, FP32)")
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout()
fig.savefig(OUT_DIR / "attention_breakdown.png")
plt.close(fig)

print(f"Saved charts to {OUT_DIR}")
