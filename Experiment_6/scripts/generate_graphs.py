"""
Experiment 6 - Memory Optimization in CUDA
Graph generator.

Reads  : ../results/timing_results.csv
Writes : ../graphs/*.png
         ../results/summary_metrics.csv

Usage  : python scripts/generate_graphs.py   (run from the Experiment_6 folder)
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "graphs")
os.makedirs(OUT, exist_ok=True)

# Spec-sheet values for the RTX 5060 Ti (not measured in the lab)
PEAK_BW_GBS = 448.0          # 128-bit GDDR7 at 28 Gbps
PEAK_GFLOPS = 23700.0        # 4608 CUDA cores x 2 FLOP x 2.572 GHz

t = pd.read_csv(os.path.join(RES, "timing_results.csv"))
me = t[t.Source.str.startswith("Measured")].set_index("Kernel")
ref = t[t.Source.str.startswith("Lab manual")].set_index("Kernel")

U, C, M = "Transpose uncoalesced", "Transpose coalesced", "Naive matrix multiplication"
C_UNC, C_COA, C_MM, C_REF, C_PEAK = "#DC2626", "#16A34A", "#2563EB", "#9CA3AF", "#6B7280"
DARK = "#1F2937"

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- summary --
NT, NM = 4096, 1024
bytes_t = 2 * NT * NT * 4                     # one read + one write of every float
flops_m = 2 * NM ** 3                          # one multiply + one add per k
tu, tc, tm = me.loc[U, "Time_ms"], me.loc[C, "Time_ms"], me.loc[M, "Time_ms"]
bw_u = bytes_t / (tu * 1e6)
bw_c = bytes_t / (tc * 1e6)
gf = flops_m / (tm * 1e6)
loads_bytes = 2 * NM ** 3 * 4                  # 2 global loads of 4 bytes per k, per thread

summary = pd.DataFrame([
    ["Bytes moved per transpose (2 x N x N x 4, N = 4096)", bytes_t, "bytes"],
    ["Speedup, uncoalesced / coalesced (by hand)", round(tu / tc, 3), "x"],
    ["Uncoalesced bandwidth (by hand, from rounded time)", round(bw_u, 1), "GB/s"],
    ["Coalesced bandwidth (by hand, from rounded time)", round(bw_c, 1), "GB/s"],
    ["Uncoalesced bandwidth as % of 448 GB/s peak", round(me.loc[U, "Bandwidth_GB_s"] / PEAK_BW_GBS * 100, 1), "%"],
    ["Coalesced bandwidth as % of 448 GB/s peak", round(me.loc[C, "Bandwidth_GB_s"] / PEAK_BW_GBS * 100, 1), "%"],
    ["Naive matmul floating-point operations (2 x N^3, N = 1024)", flops_m, "FLOP"],
    ["Naive matmul GFLOPS (by hand, from rounded time)", round(gf, 1), "GFLOPS"],
    ["Naive matmul as % of 23.7 TFLOP/s FP32 peak", round(me.loc[M, "GFLOPS"] / PEAK_GFLOPS * 100, 1), "%"],
    ["Global loads per thread in naive matmul (2 x N)", 2 * NM, "loads"],
    ["Bytes requested by all loads in naive matmul (2 x N^3 x 4)", loads_bytes, "bytes"],
    ["Request rate if every load went to DRAM (bytes / time)", round(loads_bytes / (tm * 1e6), 0), "GB/s"],
], columns=["Metric", "Value", "Unit"])
summary.to_csv(os.path.join(RES, "summary_metrics.csv"), index=False)

# ------------------------------------------------ 01 access pattern idea --
fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
for ax, title, stride, col in [
    (axes[0], "Coalesced: thread i uses address base + i", 1, C_COA),
    (axes[1], "Uncoalesced: thread i uses address base + i x N", 4, C_UNC),
]:
    ax.set_xlim(-0.5, 32.5)
    ax.set_ylim(-0.75, 3.2)
    ax.axis("off")
    ax.set_title(title, fontsize=12, color=DARK, loc="left")
    for i in range(8):                                   # 8 of the 32 threads of a warp
        ax.add_patch(FancyBboxPatch((i * 4 + 0.6, 2.25), 2.8, 0.7, boxstyle="round,pad=0.02",
                                    fc="#E5E7EB", ec=DARK, lw=1))
        ax.text(i * 4 + 2.0, 2.6, f"T{i}", ha="center", va="center", fontsize=10)
    for a in range(32):                                  # memory addresses
        used = (a % stride == 0) and (a // stride < 8)
        ax.add_patch(plt.Rectangle((a, 0.0), 0.95, 0.7, fc=col if used else "white", ec="#9CA3AF", lw=0.8))
    for i in range(8):
        a = i * stride
        if a < 32:
            ax.annotate("", xy=(a + 0.47, 0.75), xytext=(i * 4 + 2.0, 2.2),
                        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.9))
axes[0].text(16, -0.45, "global memory: neighbouring addresses -> few wide transactions",
             ha="center", fontsize=10, color=C_COA)
axes[1].text(16, -0.45, "global memory: addresses far apart -> many separate transactions",
             ha="center", fontsize=10, color=C_UNC)
save(fig, "01_coalesced_vs_uncoalesced_access.png")

# ------------------------------------------------------- 02 transpose time --
fig, ax = plt.subplots(figsize=(7, 4.5))
vals = [tu, tc]
bars = ax.bar(["Uncoalesced\n(naive)", "Coalesced\n(shared-memory tile)"], vals, color=[C_UNC, C_COA], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f} ms", ha="center", fontsize=11, weight="bold")
ax.set_ylabel("Average time per launch (ms)")
ax.set_title(f"Matrix transpose, N = 4096: coalesced is {tu / tc:.2f}x faster")
ax.set_ylim(0, max(vals) * 1.2)
save(fig, "02_transpose_execution_time.png")

# --------------------------------------------------------- 03 bandwidth --
fig, ax = plt.subplots(figsize=(7.5, 4.5))
bws = [me.loc[U, "Bandwidth_GB_s"], me.loc[C, "Bandwidth_GB_s"]]
bars = ax.bar(["Uncoalesced", "Coalesced"], bws, color=[C_UNC, C_COA], width=0.55)
ax.axhline(PEAK_BW_GBS, ls="--", color=C_PEAK)
ax.text(1.45, PEAK_BW_GBS + 8, "448 GB/s peak (spec sheet)", ha="right", color=C_PEAK, fontsize=10)
for b, v in zip(bars, bws):
    ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.1f} GB/s\n({v / PEAK_BW_GBS * 100:.0f} % of peak)",
            ha="center", fontsize=10.5, weight="bold")
ax.set_ylabel("Effective bandwidth (GB/s)")
ax.set_title("Transpose bandwidth = 2 x N x N x 4 bytes / time")
ax.set_ylim(0, 520)
save(fig, "03_transpose_effective_bandwidth.png")

# ------------------------------------------------------ 04 naive matmul --
fig, ax = plt.subplots(figsize=(8.5, 3.6))
gfl = me.loc[M, "GFLOPS"]
ax.barh(["FP32 peak\n(spec sheet)", "Naive matmul\n(measured)"], [PEAK_GFLOPS, gfl], color=[C_REF, C_MM], height=0.5)
ax.text(PEAK_GFLOPS - 300, 0, "about 23,700 GFLOPS", va="center", ha="right", fontsize=10.5, color="white", weight="bold")
ax.text(gfl + 300, 1, f"{gfl:,.1f} GFLOPS  ({gfl / PEAK_GFLOPS * 100:.1f} % of peak)", va="center", fontsize=10.5, weight="bold")
ax.set_xlabel("GFLOPS (billion floating-point operations per second)")
ax.set_title(f"Naive matrix multiplication, N = 1024: {tm:.3f} ms, far below the GPU's peak")
ax.set_xlim(0, PEAK_GFLOPS * 1.05)
save(fig, "04_naive_matmul_vs_peak.png")

# ------------------------------------------- 05 measured vs manual sample --
fig, ax = plt.subplots(figsize=(9, 4.6))
names = [U, C, M]
labels = ["Transpose\nuncoalesced", "Transpose\ncoalesced", "Naive matmul"]
x = range(len(names))
w = 0.36
mv = [me.loc[n, "Time_ms"] for n in names]
rv = [ref.loc[n, "Time_ms"] for n in names]
b1 = ax.bar([i - w / 2 for i in x], mv, w, color=[C_UNC, C_COA, C_MM], label="Measured (RTX 5060 Ti)")
b2 = ax.bar([i + w / 2 for i in x], rv, w, color=C_REF, label="Manual sample (Tesla T4, illustrative)")
for b, v in list(zip(b1, mv)) + list(zip(b2, rv)):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", fontsize=10)
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_ylabel("Time (ms)")
ax.set_title(f"Same pattern as the manual: speedup {tu / tc:.2f}x measured vs "
             f"{ref.loc[U, 'Time_ms'] / ref.loc[C, 'Time_ms']:.2f}x in the sample")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C_MM, label="Measured (RTX 5060 Ti), coloured bars"),
                   Patch(color=C_REF, label="Manual sample (Tesla T4, illustrative)")], frameon=False)
ax.set_ylim(0, max(rv) * 1.18)
save(fig, "05_measured_vs_manual_sample.png")

print("Graphs written to", OUT)
print(summary.to_string(index=False))
