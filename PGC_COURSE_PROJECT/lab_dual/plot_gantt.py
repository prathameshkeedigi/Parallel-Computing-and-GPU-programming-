"""Gantt charts of the real dual-GPU runs (E8): one figure per seed, one panel per policy, rows = GPU 0 / GPU 1.
Input : results_dual/sched_<policy>_seed<N>.csv (measured start/end and GPUs of each job).
Output: results_dual/figures/gantt_seed<N>.png"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_dual")
OUT = os.path.join(RES, "figures"); os.makedirs(OUT, exist_ok=True)
POL = [("fifo", "FIFO"), ("sjf", "SJF"), ("backfill", "EASY backfill"), ("pbf", "PBF (ours)")]
C1, C2, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"   # dataviz reference palette

for seed in (1, 2, 3):
    data = {p: list(csv.DictReader(open(os.path.join(RES, f"sched_{p}_seed{seed}.csv")))) for p, _ in POL}
    xmax = max(float(r["end_s"]) for rows in data.values() for r in rows) * 1.02
    fig, axes = plt.subplots(4, 1, figsize=(13, 8.5), sharex=True)
    for ax, (p, name) in zip(axes, POL):
        rows = data[p]
        jct = sum(float(r["jct_s"]) for r in rows) / len(rows)
        mk = max(float(r["end_s"]) for r in rows)
        for r in rows:
            s, e = float(r["start_s"]), float(r["end_s"])
            gp = [int(g) for g in r["gpus"].split("+")]
            col = C2 if len(gp) == 2 else C1
            lo, hi = min(gp), max(gp)
            ax.broken_barh([(s, e - s)], (lo - 0.38, hi - lo + 0.76), facecolors=col, edgecolors="white", linewidth=1.5)
            if e - s > 3.2:
                ax.text((s + e) / 2, (lo + hi) / 2, r["job"], ha="center", va="center", fontsize=7, color="white")
        ax.set_yticks([0, 1]); ax.set_yticklabels(["GPU 0", "GPU 1"], color=INK, fontsize=9)
        ax.set_ylim(1.6, -0.6); ax.set_xlim(0, xmax)
        ax.set_title(f"{name}  -  avg JCT {jct:.1f} s, last job ends {mk:.1f} s", loc="left", fontsize=10, color=INK)
        ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(MUTED); ax.tick_params(colors=MUTED, labelsize=8)
    axes[-1].set_xlabel("time since first job submitted (s), measured on 2x RTX 4500 Ada", color=INK, fontsize=9)
    fig.legend(handles=[Patch(color=C1, label="1-GPU job"), Patch(color=C2, label="2-GPU gang job (GPU 0+1 together)")],
               loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle(f"Dual-GPU lab run E8, seed {seed}: same 30 jobs under four policies", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(OUT, f"gantt_seed{seed}.png")
    fig.savefig(path, dpi=150); plt.close(fig)
    print("wrote", path)
