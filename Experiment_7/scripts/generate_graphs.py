"""
Experiment 7 - Profiling and GPU Utilization
Graph generator.

Reads  : ../results/raw/trace_baseline.json, trace_optimized.json   (torch.profiler traces)
         ../results/raw/smi_baseline.csv,   smi_optimized.csv       (nvidia-smi logs, 100 ms)
         ../results/run_results.csv, analyzer_results.csv, kernel_times.csv
Writes : ../graphs/*.png
         ../results/summary_metrics.csv
         ../results/kernel_classification.csv
         ../results/nvidia_smi_summary.csv

Usage  : python scripts/generate_graphs.py   (run from the Experiment_7 folder)
"""

import json
import os

import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
RAW = os.path.join(RES, "raw")
OUT = os.path.join(ROOT, "graphs")
os.makedirs(OUT, exist_ok=True)

# Spec-sheet values for the RTX 5060 Ti (not measured in the lab)
PEAK_BW_GBS = 448.0
PEAK_GFLOPS = 23700.0
RIDGE = PEAK_GFLOPS / PEAK_BW_GBS           # FLOP per byte

# Workload size (program defaults)
R, N = 16384, 1024
BATCH_BYTES = R * N * 4

C_BASE, C_OPT, C_COPY, C_KER, C_IDLE = "#DC2626", "#16A34A", "#F59E0B", "#2563EB", "#D1D5DB"
GREY = "#6B7280"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

run = pd.read_csv(os.path.join(RES, "run_results.csv")).set_index("Mode")
ana = pd.read_csv(os.path.join(RES, "analyzer_results.csv")).set_index("Mode")
ker = pd.read_csv(os.path.join(RES, "kernel_times.csv"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=160)
    plt.close(fig)


def load_trace(mode):
    with open(os.path.join(RAW, f"trace_{mode}.json"), encoding="utf-8") as f:
        ev = json.load(f)["traceEvents"]
    gpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy")]
    t0 = min(e["ts"] for e in gpu)
    return [{"cat": e["cat"], "name": e["name"], "start": (e["ts"] - t0) / 1000,
             "dur": e["dur"] / 1000, "stream": e.get("args", {}).get("stream"),
             "bytes": e.get("args", {}).get("bytes")} for e in gpu]


def load_smi(mode):
    df = pd.read_csv(os.path.join(RAW, f"smi_{mode}.csv"), skipinitialspace=True)
    util = df.iloc[:, 0].str.replace("%", "").astype(int)
    mem = df.iloc[:, 1].str.replace("MiB", "").astype(int)
    return util.tolist(), mem.tolist()


def timed_run(util, threshold=40):
    """Longest continuous block of samples at or above the threshold = the timed 200-batch run."""
    best, cur = [], []
    for i, u in enumerate(util):
        if u >= threshold:
            cur.append(i)
        else:
            best, cur = (cur if len(cur) > len(best) else best), []
    return cur if len(cur) > len(best) else best


traces = {m: load_trace(m) for m in ("baseline", "optimized")}
smi = {m: load_smi(m) for m in ("baseline", "optimized")}

# ------------------------------------------------- copies from the traces --
copy_rows = []
for m, tr in traces.items():
    h2d = [e for e in tr if e["cat"] == "gpu_memcpy" and "HtoD" in e["name"]]
    avg_ms = sum(e["dur"] for e in h2d) / len(h2d)
    copy_rows.append([m, h2d[0]["name"], len(h2d), round(avg_ms, 3),
                      round(BATCH_BYTES / (avg_ms * 1e6), 2), sorted({e["stream"] for e in h2d})])
copies = pd.DataFrame(copy_rows, columns=["Mode", "Copy", "Calls", "Avg_ms_per_batch", "GB_per_s", "Streams"])

# ---------------------------------------------------- nvidia-smi summary --
smi_rows = []
for m, (util, mem) in smi.items():
    idx = timed_run(util)
    w = [util[i] for i in idx]
    smi_rows.append([m, len(util), len(w), round(len(w) * 0.1, 1), round(sum(w) / len(w), 1), max(mem)])
smi_sum = pd.DataFrame(smi_rows, columns=["Mode", "Samples_total", "Samples_in_timed_run",
                                          "Timed_run_length_s_approx", "Avg_GPU_util_pct_timed_run",
                                          "Peak_memory_used_MiB"])
smi_sum.to_csv(os.path.join(RES, "nvidia_smi_summary.csv"), index=False)

# ------------------------------------------------- kernel classification --
flops = {"GEMM": 2 * R * N * N, "add": R * N, "mul": R * N, "relu": R * N, "sum": R * N}
bytes_ = {"GEMM": (R * N + N * N + R * N) * 4, "add": 2 * R * N * 4, "mul": 2 * R * N * 4,
          "relu": 2 * R * N * 4, "sum": R * N * 4 + R * 4}
kb = ker[ker.Mode == "baseline"].copy()
kb["Short"] = kb.Kernel.str.split(" ").str[0]
cls = []
for _, k in kb.iterrows():
    s = k.Short
    ai = flops[s] / bytes_[s]
    per_call_ms = k.Total_ms / k.Calls
    gflops = flops[s] / (per_call_ms * 1e6)
    gbs = bytes_[s] / (per_call_ms * 1e6)
    cls.append([s, k.Operation, int(k.Calls), k.Total_ms, round(per_call_ms, 3), flops[s], bytes_[s],
                round(ai, 3), round(RIDGE, 1), "compute-bound" if ai > RIDGE else "memory-bound",
                k.Analyzer_label, round(gflops, 1), round(gflops / PEAK_GFLOPS * 100, 1),
                round(gbs, 1), round(gbs / PEAK_BW_GBS * 100, 1)])
cls = pd.DataFrame(cls, columns=["Kernel", "Operation", "Calls", "Total_ms", "Per_call_ms", "FLOPs_per_call",
                                 "Bytes_per_call", "AI_FLOP_per_byte", "Ridge_point", "Label_from_AI",
                                 "Analyzer_label", "Achieved_GFLOPS", "Pct_of_FP32_peak",
                                 "Achieved_GB_per_s", "Pct_of_bandwidth_peak"])
cls.to_csv(os.path.join(RES, "kernel_classification.csv"), index=False)

# ---------------------------------------------------------------- summary --
b, o = run.loc["baseline"], run.loc["optimized"]
ab, ao = ana.loc["baseline"], ana.loc["optimized"]
cb, co = copies.set_index("Mode").loc["baseline"], copies.set_index("Mode").loc["optimized"]
sb, so = smi_sum.set_index("Mode").loc["baseline"], smi_sum.set_index("Mode").loc["optimized"]
elem_ms = kb[kb.Short.isin(["add", "mul", "relu"])].Total_ms.sum()
summary = pd.DataFrame([
    ["Speedup (baseline total time / optimized total time)", round(b.Total_time_s / o.Total_time_s, 3), "x"],
    ["Per-batch time saved", round(b.Per_batch_ms - o.Per_batch_ms, 2), "ms"],
    ["Throughput increase", round((o.Throughput_batches_per_s / b.Throughput_batches_per_s - 1) * 100, 1), "%"],
    ["Checksums equal", b.Checksum == o.Checksum, ""],
    ["Analyzer GPU utilization change", round(ao.GPU_utilization_pct - ab.GPU_utilization_pct, 1), "points"],
    ["nvidia-smi average GPU-Util during timed run, baseline", sb.Avg_GPU_util_pct_timed_run, "%"],
    ["nvidia-smi average GPU-Util during timed run, optimized", so.Avg_GPU_util_pct_timed_run, "%"],
    ["H2D copy per batch, pageable (baseline)", cb.Avg_ms_per_batch, "ms"],
    ["H2D copy per batch, pinned (optimized)", co.Avg_ms_per_batch, "ms"],
    ["H2D copy speed, pageable", cb.GB_per_s, "GB/s"],
    ["H2D copy speed, pinned", co.GB_per_s, "GB/s"],
    ["Pinned copy speed / pageable copy speed", round(co.GB_per_s / cb.GB_per_s, 2), "x"],
    ["Share of H2D copy time hidden behind kernels (optimized)",
     round(ao.Copy_kernel_overlap_ms / ao.Copy_busy_ms * 100, 1), "%"],
    ["Kernel time per batch, baseline (kernel busy / 10)", round(ab.Kernel_busy_ms / 10, 2), "ms"],
    ["Kernel time per batch, optimized (kernel busy / 10)", round(ao.Kernel_busy_ms / 10, 2), "ms"],
    ["Element-wise kernels (relu + mul + add) share of kernel time, baseline",
     round(elem_ms / ab.Kernel_busy_ms * 100, 1), "%"],
    ["Ridge point of RTX 5060 Ti (23.7 TFLOP/s / 448 GB/s)", round(RIDGE, 1), "FLOP/byte"],
], columns=["Metric", "Value", "Unit"])
summary.to_csv(os.path.join(RES, "summary_metrics.csv"), index=False)

# --------------------------------------------- 01 timeline before / after --
fig, axes = plt.subplots(2, 1, figsize=(13, 5.2), sharex=True)
xmax = max(max(e["start"] + e["dur"] for e in tr) for tr in traces.values())
for ax, (m, tr), title in zip(axes, traces.items(),
                              ["BEFORE: baseline (pageable memory, one stream)",
                               "AFTER: optimized (pinned memory, copy stream + compute stream)"]):
    for e in tr:
        row = 1 if e["cat"] == "gpu_memcpy" else 0
        col = C_COPY if row == 1 else C_KER
        ax.broken_barh([(e["start"], max(e["dur"], 0.08))], (row - 0.35, 0.7), facecolors=col)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Kernels\n(compute)", "Memory copies"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0, xmax * 1.01)
    a = ana.loc[m]
    ax.set_title(f"{title}:  window {a.Profiled_window_ms:.1f} ms, kernel busy {a.GPU_utilization_pct:.1f} %, "
                 f"overlap {a.Copy_kernel_overlap_ms:.2f} ms", loc="left", fontsize=11)
axes[1].set_xlabel("Time from the first GPU event in the profiled window (ms) - 10 batches")
save(fig, "01_timeline_before_after.png")

# ------------------------------------------- 02 total time and throughput --
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, col, lab, fmt in [(axes[0], "Total_time_s", "Total time for 200 batches (s)", "{:.3f} s"),
                          (axes[1], "Throughput_batches_per_s", "Throughput (batches/s)", "{:.1f}")]:
    vals = [b[col], o[col]]
    bars = ax.bar(["Baseline", "Optimized"], vals, color=[C_BASE, C_OPT], width=0.55)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.02, fmt.format(v), ha="center", weight="bold")
    ax.set_ylabel(lab)
    ax.set_ylim(0, max(vals) * 1.2)
axes[0].set_title(f"{b.Total_time_s / o.Total_time_s:.2f}x faster")
axes[1].set_title(f"+{(o.Throughput_batches_per_s / b.Throughput_batches_per_s - 1) * 100:.0f} % batches per second")
save(fig, "02_total_time_and_throughput.png")

# ----------------------------------------------------- 03 GPU utilization --
fig, ax = plt.subplots(figsize=(9, 4.5))
labels = ["Kernel busy / window\n(analyzer, 10 batches)", "nvidia-smi GPU-Util\n(average, timed run)"]
bv = [ab.GPU_utilization_pct, sb.Avg_GPU_util_pct_timed_run]
ov = [ao.GPU_utilization_pct, so.Avg_GPU_util_pct_timed_run]
x = [0, 1]
w = 0.36
b1 = ax.bar([i - w / 2 for i in x], bv, w, color=C_BASE, label="Baseline")
b2 = ax.bar([i + w / 2 for i in x], ov, w, color=C_OPT, label="Optimized")
for bar, v in list(zip(b1, bv)) + list(zip(b2, ov)):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f} %", ha="center", weight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("GPU utilization (%)")
ax.set_ylim(0, 115)
ax.legend(frameon=False, loc="upper left")
ax.set_title("GPU utilization before and after the optimization")
save(fig, "03_gpu_utilization.png")

# ---------------------------------------------- 04 nvidia-smi over time --
fig, ax = plt.subplots(figsize=(11, 4.2))
for m, col in [("baseline", C_BASE), ("optimized", C_OPT)]:
    util, _ = smi[m]
    idx = timed_run(util)
    start = idx[0] - 10                                    # show 1 s before the timed run
    seg = util[start: idx[-1] + 11]
    ax.plot([i * 0.1 for i in range(len(seg))], seg, color=col, lw=2,
            label=f"{m.capitalize()}: timed run ~{len(idx) * 0.1:.1f} s, average {sum(util[i] for i in idx) / len(idx):.1f} %")
ax.set_xlabel("Time (s), 100 ms samples, aligned 1 s before each timed run")
ax.set_ylabel("nvidia-smi GPU-Util (%)")
ax.set_ylim(0, 110)
ax.legend(frameon=False, loc="upper right")
ax.set_title("nvidia-smi utilization log while the 200 batches ran")
save(fig, "04_nvidia_smi_utilization_over_time.png")

# ------------------------------------- 05 where the profiled window goes --
fig, ax = plt.subplots(figsize=(10, 4))
for i, (m, a) in enumerate([("Baseline", ab), ("Optimized", ao)]):
    kernel = a.Kernel_busy_ms
    copy_only = a.Copy_busy_ms - a.Copy_kernel_overlap_ms
    idle = a.Profiled_window_ms - kernel - copy_only
    left = 0
    for v, col, lab in [(kernel, C_KER, "Kernels running"), (copy_only, C_COPY, "Copy only (kernels idle)"),
                        (idle, C_IDLE, "Nothing on the GPU")]:
        ax.barh(i, v, left=left, color=col, height=0.55, label=lab if i == 0 else None)
        if v > 20:
            ax.text(left + v / 2, i, f"{v:.1f} ms", ha="center", va="center", color="white", weight="bold", fontsize=10)
        left += v
    ax.text(left + 2, i, f"total {a.Profiled_window_ms:.1f} ms\n(copy only {copy_only:.1f}, idle {idle:.1f})",
            va="center", fontsize=10)
ax.set_yticks([0, 1])
ax.set_yticklabels(["Baseline", "Optimized"])
ax.invert_yaxis()
ax.set_xlabel("Time in the profiled window of 10 batches (ms)")
ax.set_xlim(0, 250)
ax.legend(frameon=False, loc="lower right", fontsize=10)
ax.set_title("Same kernel work; the copy time is hidden behind kernels after the fix")
save(fig, "05_profiled_window_breakdown.png")

# ------------------------------------------- 06 kernel classification (AI) --
fig, ax = plt.subplots(figsize=(10, 4.5))
cols = [C_KER if l == "compute-bound" else C_COPY for l in cls.Label_from_AI]
bars = ax.bar(cls.Kernel, cls.AI_FLOP_per_byte, color=cols, width=0.55)
ax.set_yscale("log")
ax.axhline(RIDGE, ls="--", color=GREY)
ax.text(4.4, RIDGE * 1.25, f"ridge point = 23,700 / 448 = {RIDGE:.1f} FLOP/byte", ha="right", color=GREY)
for bar, v, lab in zip(bars, cls.AI_FLOP_per_byte, cls.Label_from_AI):
    ax.text(bar.get_x() + bar.get_width() / 2, v * 1.3, f"{round(v, 1) if v > 1 else v:g}\n{lab}", ha="center", fontsize=9.5)
ax.set_ylabel("Arithmetic intensity (FLOP/byte, log scale)")
ax.set_ylim(0.05, 3000)
ax.set_title("Kernel classification: above the ridge point = compute-bound")
save(fig, "06_kernel_classification_arithmetic_intensity.png")

# ------------------------------------------------ 07 pageable vs pinned --
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, col, lab, fmt in [(axes[0], "Avg_ms_per_batch", "Host-to-device copy per batch (ms)", "{:.2f} ms"),
                          (axes[1], "GB_per_s", "Copy speed (GB/s)", "{:.2f} GB/s")]:
    vals = [cb[col], co[col]]
    bars = ax.bar(["Pageable\n(baseline)", "Pinned\n(optimized)"], vals, color=[C_BASE, C_OPT], width=0.55)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.02, fmt.format(v), ha="center", weight="bold")
    ax.set_ylabel(lab)
    ax.set_ylim(0, max(vals) * 1.2)
fig.suptitle(f"67.1 MB per batch: pinned memory copies {co.GB_per_s / cb.GB_per_s:.2f}x faster", fontsize=12)
save(fig, "07_pageable_vs_pinned_copy.png")

print("Graphs written to", OUT)
print(summary.to_string(index=False))
print()
print(cls[["Kernel", "Per_call_ms", "AI_FLOP_per_byte", "Label_from_AI", "Achieved_GFLOPS",
           "Pct_of_FP32_peak", "Achieved_GB_per_s", "Pct_of_bandwidth_peak"]].to_string(index=False))
print()
print(copies.to_string(index=False))
print(smi_sum.to_string(index=False))
