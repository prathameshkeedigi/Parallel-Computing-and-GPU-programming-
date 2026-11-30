<div align="center">

# Experiment 7 — Profiling and GPU Utilization
### torch.profiler Timelines · Idle-Gap Analysis · Compute- vs Memory-Bound Kernels · Pinned Memory + Two CUDA Streams

**Course:** Parallel Computing and GPU Programming (PGC) Laboratory
**Tools:** Python 3.14.10 · PyTorch with CUDA · `torch.profiler` · `nvidia-smi`
**Platform:** Windows · NVIDIA GeForce RTX 5060 Ti

![Language](https://img.shields.io/badge/Language-Python%20%2B%20PyTorch-3776ab)
![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-1f2937)
![Speedup](https://img.shields.io/badge/Speedup-2.02x-16a34a)
![Utilization](https://img.shields.io/badge/Kernel%20busy-47.1%25%20%E2%86%92%2087.3%25-2563eb)
![Checksum](https://img.shields.io/badge/Checksum-identical-16a34a)

</div>

---

## Abstract

A GPU only does useful work **while a kernel is running**. Time spent copying data, or waiting for the CPU, is **idle time**. This experiment **profiles** a GPU workload to find where that time is lost, then **removes** most of it.

The workload processes **200 batches** of **16,384 × 1,024 floats (67.1 MB)**. Each batch is copied to the GPU, processed by a few kernels (a matrix multiplication, three element-wise operations and a sum), and the small result is copied back. Two versions are compared:

- **Baseline:** normal (**pageable**) host memory, **one stream**, every copy blocks. Copy and compute take turns.
- **Optimized:** **pinned** host memory, **two CUDA streams** (copy + compute) and **double buffering**, so the copy of batch *i + 1* runs **while** the kernels process batch *i*.

Results on an **NVIDIA GeForce RTX 5060 Ti**:

- **Total time:** 3.934 s → **1.949 s**, a **2.02× speedup**; throughput **50.8 → 102.6 batches/s**.
- **Checksum identical** in both versions (4.198830e+09): the optimization did not change the results.
- **Kernel busy / profiled window** (analyzer): **47.1 % → 87.3 %**. **Idle gaps > 50 µs:** 9 (88.11 ms) → **0**. **Copy overlapped with kernels:** 0 → **39.45 ms**.
- **nvidia-smi GPU-Util** (average during the timed run): **72.7 % → 100 %**.
- **Host-to-device copy:** pageable 9.64 ms per batch (6.96 GB/s) → pinned **4.98 ms** (13.47 GB/s), **1.94× faster**.
- **Kernel classification:** the **GEMM** (arithmetic intensity 248 FLOP/byte) is **compute-bound**; ReLU, multiply, add (0.125) and sum (0.25) are **memory-bound**. The GPU's ridge point is **52.9 FLOP/byte**.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Aim and Objectives](#2-aim-and-objectives)
3. [Basic Concepts](#3-basic-concepts)
4. [Experimental Setup](#4-experimental-setup)
5. [Methodology and Workflow](#5-methodology-and-workflow)
6. [Environment Preparation](#6-environment-preparation)
7. [The Programs](#7-the-programs)
8. [Runs and Output](#8-runs-and-output)
9. [Consolidated Results](#9-consolidated-results)
10. [Performance Analysis](#10-performance-analysis)
11. [Bottlenecks Found and Fixes Applied](#11-bottlenecks-found-and-fixes-applied)
12. [Observations and Limitations](#12-observations-and-limitations)
13. [Troubleshooting](#13-troubleshooting)
14. [Important Terms](#14-important-terms)
15. [Viva Questions and Answers](#15-viva-questions-and-answers)
16. [Conclusion](#16-conclusion)
17. [Repository Structure and Reproduction](#17-repository-structure-and-reproduction)
18. [References](#18-references)

---

## 1. Introduction

Experiments 5 and 6 measured **single kernels**. A real GPU job (for example, a model processing a stream of data) is a **pipeline**: data must reach the GPU, kernels must run, and results must come back. If these steps run **one after another**, the GPU's compute units sit idle during every copy.

```text
BASELINE  (one stream: each step waits for the previous one)
  copy engine : [ copy b0 ]                 [ copy b1 ]                 [ copy b2 ]
  compute     :            [ kernels b0 ]              [ kernels b1 ]              ...

OPTIMIZED (two streams: copy of the next batch hidden behind the current kernels)
  copy stream : [ copy b0 ][ copy b1 ]   [ copy b2 ]   [ copy b3 ]
  compute     :            [ kernels b0 ][ kernels b1 ][ kernels b2 ][ ...
```

A **profiler** records exactly when each copy and each kernel ran, so the idle time can be **seen and measured** instead of guessed.

---

## 2. Aim and Objectives

**Aim** (from the lab manual): Profile a GPU workload to find where time is lost, then improve utilization by overlapping data transfer with computation.

**Objectives (learning outcomes):**

1. Capture a **timeline** of a GPU program and identify **idle GPU gaps** and **host–device data transfers**.
2. Classify each kernel as **compute-bound** or **memory-bound** using **arithmetic intensity**.
3. Apply **pinned host memory** and **two CUDA streams** to overlap copy with compute.
4. Quantify the improvement using **GPU utilization** and **total run time**.

---

## 3. Basic Concepts

### 3.1 GPU utilization and idle time

| Term | Meaning |
|:--|:--|
| **GPU utilization (analyzer)** | Kernel busy time ÷ profiled window. Measured from the trace |
| **GPU-Util (nvidia-smi)** | The share of each sample period in which **at least one kernel** was running. It shows *whether* the GPU was in use, not *how fully* it was used |
| **Idle gap** | A period between two kernels with no kernel running (the analyzer counts gaps > 50 µs) |

### 3.2 Pageable vs pinned host memory

| | Pageable (normal) | Pinned (page-locked) |
|:--|:--|:--|
| Can the OS move it? | Yes | No |
| How it reaches the GPU | The driver first copies it into a hidden **pinned staging buffer**, then the GPU's DMA engine reads that | The GPU's **DMA engine reads it directly** |
| Speed | slower | faster |
| Asynchronous copy (`non_blocking=True`) | No | **Yes**: the call returns immediately |
| PyTorch | `torch.randn(...)` | `.pin_memory()` or `pin_memory=True` |

### 3.3 CUDA streams and double buffering

- A **stream** is a queue of GPU work. Work **in one stream** runs **in order**; work in **different streams** may run **at the same time**.
- **Copy stream:** host-to-device copies. **Compute stream:** kernels and the small result copy.
- **Double buffering:** two GPU input buffers. While the kernels read buffer *k*, the next batch is copied into the other buffer.
- **CUDA events** keep the two streams correct:
  - `copied[k]`: "buffer *k* is filled", so the kernels may start;
  - `freed[k]`: "the kernels have finished with buffer *k*", so it may be overwritten.

### 3.4 Compute-bound vs memory-bound

| Quantity | Formula |
|:--|:--|
| **Arithmetic intensity (AI)** | $\dfrac{\text{FLOPs performed}}{\text{bytes moved to/from GPU memory}}$ |
| **Ridge point** | $\dfrac{\text{peak FLOP/s}}{\text{peak memory bandwidth}}$ |
| **Rule** | AI **above** the ridge point → **compute-bound**; AI **below** → **memory-bound** |

For the RTX 5060 Ti (spec sheet): ridge point = 23,700 GFLOP/s ÷ 448 GB/s = **52.9 FLOP/byte**.

### 3.5 The work done for one batch (`compute()`)

```python
y = x                          # x: one batch, 16384 x 1024 floats
for _ in range(3):             # reps = 3
    y = y @ w                  # GEMM (16384 x 1024) @ (1024 x 1024)   -> expected compute-bound
    y = torch.relu(y)          # element-wise                          -> expected memory-bound
    y = y.mul_(0.5).add_(1.0)  # two element-wise kernels              -> expected memory-bound
return y.sum(dim=1)            # reduction to 16384 values             -> expected memory-bound
```

So each batch launches **13 kernels** (3 × 4 + 1). In the 10 profiled batches that is **130 kernels**, which matches the trace.

---

## 4. Experimental Setup

### 4.1 Environment

| Item | Value |
|:--|:--|
| GPU | **NVIDIA GeForce RTX 5060 Ti**, 16,311 MiB, **36 SMs**, compute capability 12.0 (from the trace files) |
| NVIDIA driver | **616.92**, **WDDM** mode, CUDA 13.4 (same PC, same morning: Experiment 6 screenshots 01–02) |
| Python | **3.14.10** (64-bit), installed during the lab (screenshot 01) |
| PyTorch version | Not captured |
| `torch.cuda.is_available()` check | Not captured (the runs found the GPU, so CUDA worked) |
| Profiler | `torch.profiler`, Chrome-trace JSON |
| Working folder | `C:\Users\PowerX\Documents\Experiment7_GPU_Profiling` |
| Date | 28 November 2026 (09:05 – 09:28) |
| Workload | 200 batches, 16,384 × 1,024 floats per batch (**67.1 MB**), `reps = 3`, 10 profiled batches |
| CPU model | Not captured |
| Peak memory bandwidth / FP32 | **448 GB/s** / **about 23.7 TFLOP/s** (spec sheet, not measured) |

Full list: [`results/system_info.csv`](results/system_info.csv).

### 4.2 Manual vs actual

| Item | Manual | Actual | Effect |
|:--|:--|:--|:--|
| Sample GPU | about 12.7 TFLOP/s, 360 GB/s, PCIe 3.0 x16 | **RTX 5060 Ti** | Different absolute times (expected) |
| Folder | `exp8` | `Experiment7_GPU_Profiling` | None |
| Setup check (Step 0) | `nvidia-smi`, `python --version`, `pip install torch`, `torch.cuda.is_available()` | Python installer shown; the other checks were **not captured** | PyTorch version unknown |
| Perfetto timelines (Steps 2 and 5) | Before/after screenshots from ui.perfetto.dev | **Not captured** | The timelines in Fig. 1 are **drawn from the same trace files** by the graph script |
| `gpu_workload.py`, `analyze_trace.py` | manual's code | Same logic. Different print layout; the analyzer also treats `matmul` in a name as compute-bound and counts only positive gaps | No effect on the numbers |
| Optional runs (`--reps 1`, `--reps 8`) | suggested | not done | — |

---

## 5. Methodology and Workflow

```mermaid
flowchart LR
    P[Install Python 3.14.10<br/>copy the 2 scripts] --> L1[Terminal 2:<br/>nvidia-smi log<br/>smi_baseline.csv]
    L1 --> B[Terminal 1:<br/>gpu_workload.py<br/>--mode baseline --profile]
    B --> A1[analyze_trace.py<br/>trace_baseline.json]
    A1 --> L2[Terminal 2:<br/>nvidia-smi log<br/>smi_optimized.csv]
    L2 --> O[gpu_workload.py<br/>--mode optimized --profile]
    O --> A2[analyze_trace.py<br/>both traces]
    style B fill:#FEE2E2
    style O fill:#DCFCE7
```

**What one run of `gpu_workload.py` does:**

1. Creates **4 host batches** (re-used in a cycle to save RAM): pageable for the baseline, **pinned** for the optimized version. Creates the 1024 × 1024 weight matrix on the GPU.
2. **Warm-up:** runs 3 batches, not timed (CUDA start-up, cuBLAS set-up, memory allocator).
3. **Timed run:** 200 batches, timed with `time.perf_counter()` and `torch.cuda.synchronize()`. Prints total time, per-batch time, throughput and the **checksum** (sum of all results).
4. **Profiled run** (`--profile`): runs **10 more batches** under `torch.profiler` and saves the timeline as `trace_<mode>.json`.

**What `analyze_trace.py` does:** it reads every kernel and copy event from the trace, merges overlapping intervals, and reports the profiled window, kernel busy time, utilization, copy time, copy/kernel overlap and idle gaps > 50 µs. It labels each kernel by **name** (GEMM/cuBLAS/CUTLASS → compute-bound, everything else → memory-bound). The manual says this label is only a hint, which must be checked with the arithmetic intensity (Section 9.3).

The seven screenshots were renamed in execution order and saved in [`screenshots/`](screenshots); their text was typed into [`results/raw/`](results/raw). The two trace files and the two `nvidia-smi` logs produced in the lab are kept unchanged in [`results/raw/`](results/raw).

---

## 6. Environment Preparation

| Step | Command / action | Purpose | Result |
|:-:|:--|:--|:--|
| 1 | Install Python 3.14.10 (64-bit) | Python for PyTorch | "Setup was successful" |
| 2 | Install PyTorch with CUDA | GPU tensors and the profiler | Not captured |
| 3 | Save `gpu_workload.py` and `analyze_trace.py` in `Documents\Experiment7_GPU_Profiling` | The provided scripts | Both files present (screenshot 07, `dir`) |
| 4 | In a **second** terminal: `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_<mode>.csv` | Log GPU-Util and memory every 100 ms during each run (stopped with Ctrl+C) | `smi_baseline.csv` (266 samples), `smi_optimized.csv` (194 samples) |

<p align="center">
  <img src="screenshots/01_python_3_14_10_installed.png" width="55%" alt="Python installed"><br>
  <em>01 — Python 3.14.10 (64-bit) installed.</em>
</p>

<p align="center">
  <img src="screenshots/02_nvidia_smi_utilization_logging.png" width="80%" alt="nvidia-smi logging"><br>
  <em>02 — Second terminal: <code>nvidia-smi</code> utilization logging for the baseline and the optimized run.</em>
</p>

---

## 7. The Programs

Full source: [`src/gpu_workload.py`](src/gpu_workload.py) and [`src/analyze_trace.py`](src/analyze_trace.py).

### 7.1 Baseline: pageable memory, one stream, blocking copies

```python
def run_baseline(host, weights, reps, nbatches):
    results = []
    for i in range(nbatches):
        x = host[i % len(host)].cuda()      # blocking copy from PAGEABLE memory
        result = compute(x, weights, reps)  # kernels
        results.append(result.cpu())        # blocking copy back: the CPU waits for the GPU
    torch.cuda.synchronize()
    return torch.stack(results)
```

Every step waits for the previous one. While the batch is being copied, no kernel can run; while the kernels run, nothing is copied. `.cpu()` also makes the **CPU wait** every batch, so the next copy cannot be queued early.

### 7.2 Optimized: pinned memory, two streams, double buffering

```python
copy_stream    = torch.cuda.Stream()                    # stream 1: data transfer
compute_stream = torch.cuda.Stream()                    # stream 2: computation
buffers = [torch.empty(rows, cols, device="cuda") for _ in range(2)]   # double buffer
copied  = [torch.cuda.Event() for _ in range(2)]        # "buffer k is filled"
freed   = [torch.cuda.Event() for _ in range(2)]        # "buffer k can be reused"
output_host = torch.empty(nbatches, rows, pin_memory=True)            # pinned result buffer

def issue_copy(i):
    k = i % 2
    copy_stream.wait_event(freed[k])                    # do not overwrite a busy buffer
    with torch.cuda.stream(copy_stream):
        buffers[k].copy_(host[i % len(host)], non_blocking=True)   # async copy from PINNED memory
        copied[k].record(copy_stream)

issue_copy(0)
for i in range(nbatches):
    k = i % 2
    if i + 1 < nbatches:
        issue_copy(i + 1)                               # prefetch the NEXT batch
    compute_stream.wait_event(copied[k])                # wait only for THIS batch
    with torch.cuda.stream(compute_stream):
        result = compute(buffers[k], weights, reps)
        freed[k].record(compute_stream)                 # buffer k free after its kernels
        output_host[i].copy_(result, non_blocking=True) # async copy back into pinned memory
torch.cuda.synchronize()                                # one wait, at the very end
```

**Answers to the manual's Step 4 questions:**

| Question | Answer |
|:--|:--|
| Which lines allocate pinned memory? | `batch = batch.pin_memory()` in `make_host_batches` (input batches) and `torch.empty(nbatches, rows, pin_memory=True)` (result buffer) |
| Which stream does the copy and which does the compute? | `copy_stream` does the host-to-device copies; `compute_stream` does the kernels and the small device-to-host copy. The trace confirms it: the H2D copies are on stream 29, the kernels on stream 33 |
| What would go wrong without `freed[k]` and `copied[k]`? | A **data race**: a buffer could be **overwritten** by the next copy while kernels still read it, or **read** by kernels before its copy has finished. The results, and the checksum, would be wrong |

---

## 8. Runs and Output

### 8.1 Step 1: baseline run

```text
> python gpu_workload.py --mode baseline --profile
GPU             : NVIDIA GeForce RTX 5060 Ti
Mode            : baseline
Batch size      : 67 MB
Batches         : 200
Total time      : 3.934 s
Per batch       : 19.67 ms
Throughput      : 50.8 batches/s
Checksum        : 4.198830e+09
Trace saved     : trace_baseline.json
...
Memcpy HtoD (Pageable -> Device)   96.400ms  51.49%   10 calls
Self CUDA time total: 187.236ms
```

<p align="center">
  <img src="screenshots/03_baseline_run_and_profiler_table.png" width="80%" alt="Baseline run"><br>
  <em>03 — Baseline run: 3.934 s, checksum 4.198830e+09; the profiler table shows the pageable copy as the largest item (51.5 % of CUDA time).</em>
</p>

### 8.2 Step 2: analyze the baseline trace

```text
> python analyze_trace.py trace_baseline.json
Profiled window             :    192.53 ms
Kernel busy time            :     90.77 ms
GPU utilization (busy/span) :      47.1 %
Copy busy time              :     96.47 ms
Copy/kernel overlap         :      0.00 ms
Idle gaps > 50 us           :         9 (total 88.11 ms)
```

<p align="center">
  <img src="screenshots/04_analyze_trace_baseline.png" width="80%" alt="Analyze baseline"><br>
  <em>04 — Baseline analysis: GPU busy only 47.1 % of the window, no overlap, 9 idle gaps.</em>
</p>

### 8.3 Step 4: optimized run

```text
> python gpu_workload.py --mode optimized --profile
Total time      : 1.949 s
Per batch       : 9.74 ms
Throughput      : 102.6 batches/s
Checksum        : 4.198830e+09
Trace saved     : trace_optimized.json
...
Memcpy HtoD (Pinned -> Device)     49.808ms  35.19%   10 calls
Self CUDA time total: 141.559ms
```

<p align="center">
  <img src="screenshots/05_optimized_run_and_profiler_table.png" width="80%" alt="Optimized run"><br>
  <em>05 — Optimized run: 1.949 s, <b>same checksum</b>; the copy is now "Pinned" and takes about half the time.</em>
</p>

### 8.4 Step 5: compare both traces

```text
> python analyze_trace.py trace_baseline.json trace_optimized.json
COMPARISON SUMMARY
File                        Window ms    Util %   Overlap ms    Gaps
trace_baseline.json            192.53      47.1         0.00       9
trace_optimized.json           105.07      87.3        39.45       0
```

<p align="center">
  <img src="screenshots/06_analyze_trace_baseline_and_optimized.png" width="70%" alt="Analyze both"><br>
  <em>06 — Both traces analyzed: the kernel tables are almost identical; the copy changes from Pageable to Pinned.</em>
</p>

<p align="center">
  <img src="screenshots/07_comparison_summary_and_output_files.png" width="70%" alt="Comparison summary"><br>
  <em>07 — Comparison summary and the six files in the lab folder.</em>
</p>

---

## 9. Consolidated Results

### 9.1 Table 1: GPU utilization and run time (manual Section 7)

| Metric | Baseline | Optimized | Speedup / change |
|:--|--:|--:|:--|
| GPU model | RTX 5060 Ti | RTX 5060 Ti | — |
| Total time, 200 batches | **3.934 s** | **1.949 s** | **2.02× faster** |
| Time per batch | 19.67 ms | 9.74 ms | −9.93 ms |
| Throughput | 50.8 batches/s | 102.6 batches/s | +102 % |
| GPU-Util, nvidia-smi average (timed run) | **72.7 %** | **100 %** | +27.3 points |
| Kernel busy / window (analyzer, 10 batches) | **47.1 %** | **87.3 %** | +40.2 points |
| Idle gaps > 50 µs (count / ms) | 9 / 88.11 ms | **0 / 0 ms** | removed |
| Copy overlapped with kernels | 0.00 ms | **39.45 ms** | overlap achieved (79 % of the copy time hidden) |
| Host-to-device copy | **Pageable**, 9.64 ms/batch (6.96 GB/s) | **Pinned**, 4.98 ms/batch (13.47 GB/s) | 1.94× faster copy |
| Checksum | 4.198830e+09 | 4.198830e+09 | **identical** |

**How the nvidia-smi averages were taken:** the logs also contain idle samples before and after each run, plus the warm-up and the profiled run. The **timed 200-batch run** was taken as the **longest continuous block of samples at 40 % or more**: 37 samples (~3.7 s) for the baseline and 19 samples (~1.9 s) for the optimized run. These lengths match the measured total times (3.934 s and 1.949 s). Details: [`results/nvidia_smi_summary.csv`](results/nvidia_smi_summary.csv).

Data: [`results/run_results.csv`](results/run_results.csv), [`results/analyzer_results.csv`](results/analyzer_results.csv), [`results/summary_metrics.csv`](results/summary_metrics.csv).

### 9.2 Kernel times (10 profiled batches)

| Kernel (profiler name, shortened) | Operation | Calls | Baseline ms | Optimized ms | Analyzer label |
|:--|:--|:-:|--:|--:|:--|
| `cutlass_80_simt_sgemm_128x128` (GEMM) | `y @ w` | 30 | 58.86 | 59.27 | compute-bound |
| `vectorized_elementwise ... CUDAFunctorOnSelf_add` | `add_(1.0)` | 30 | 10.45 | 10.65 | memory-bound |
| `vectorized_elementwise ... MulFunctor` | `mul_(0.5)` | 30 | 10.31 | 10.43 | memory-bound |
| `vectorized_elementwise ... launch_clamp_scalar` | `relu` | 30 | 9.78 | 9.97 | memory-bound |
| `reduce_kernel ... sum_functor` | `sum(dim=1)` | 10 | 1.37 | 1.37 | memory-bound |
| **Total kernel busy time** | | **130** | **90.77** | **91.68** | |

The **kernel work is the same** in both versions (90.77 vs 91.68 ms). The whole improvement comes from **removing the idle time**, not from faster kernels. (PyTorch implements `relu` with a clamp kernel, which is why its name says `clamp_scalar`.)

### 9.3 Table 2: kernel classification by arithmetic intensity

R = 16,384 rows, N = 1,024 columns, 4 bytes per float. Ridge point of the RTX 5060 Ti = **52.9 FLOP/byte**.

| Kernel | FLOPs per call | Bytes per call (read + write) | AI (FLOP/byte) | Label from AI | Analyzer label | Agree? |
|:--|--:|--:|--:|:--|:--|:-:|
| GEMM | 2 × R × N × N = **34.36 G** | (R·N + N·N + R·N) × 4 = **138.4 MB** | **248.2** | **compute-bound** | compute-bound | ✔ |
| add | R × N = 16.8 M | 2 × R × N × 4 = 134.2 MB | **0.125** | memory-bound | memory-bound | ✔ |
| mul | 16.8 M | 134.2 MB | **0.125** | memory-bound | memory-bound | ✔ |
| relu | 16.8 M | 134.2 MB | **0.125** | memory-bound | memory-bound | ✔ |
| sum | 16.8 M | R × N × 4 + R × 4 = 67.2 MB | **0.25** | memory-bound | memory-bound | ✔ |

**Check with the measured times (baseline):**

| Kernel | Time per call | Achieved | Share of the spec-sheet peak |
|:--|--:|--:|:--|
| GEMM | 1.962 ms | **17,513 GFLOPS** | **74 %** of 23.7 TFLOP/s: limited by compute |
| add | 0.348 ms | 385 GB/s | **86 %** of 448 GB/s: limited by memory |
| mul | 0.344 ms | 391 GB/s | **87 %** of 448 GB/s: limited by memory |
| relu | 0.326 ms | 412 GB/s | **92 %** of 448 GB/s: limited by memory |
| sum | 0.137 ms | 490 GB/s | above the 448 GB/s DRAM peak, see Section 12 |

The GEMM runs close to the GPU's **compute** limit, and the element-wise kernels run close to its **memory** limit, which confirms the labels. Data: [`results/kernel_classification.csv`](results/kernel_classification.csv).

---

## 10. Performance Analysis

All graphs are made with **matplotlib** by [`scripts/generate_graphs.py`](scripts/generate_graphs.py), directly from the trace files, the `nvidia-smi` logs and the CSV files.

### 10.1 Fig. 1 — Timelines before and after (from the trace files)

<p align="center"><img src="graphs/01_timeline_before_after.png" width="100%" alt="Timeline before and after"></p>

**What the graph shows:** every orange bar is a memory copy and every blue bar is a group of kernels, exactly as recorded in the two trace files for the 10 profiled batches. **Before:** copy and kernels **take turns**. While the copy runs (about 10 ms), the kernel row is **empty**, and that empty space is the idle GPU time. **After:** the copies of the next batches (shorter, because they are pinned) sit **under** the kernels of the current batch, and the kernel row is almost **continuous**. The whole window shrinks from **192.5 ms to 105.1 ms**.

*(The manual asks for Perfetto screenshots of these timelines; they were not captured. This figure is drawn from the same trace data.)*

### 10.2 Fig. 2 — Total time and throughput

<p align="center"><img src="graphs/02_total_time_and_throughput.png" width="90%" alt="Total time and throughput"></p>

**What the graph shows:** the 200 batches take **3.934 s** with the baseline and **1.949 s** with the optimized version, **2.02× faster**. Throughput doubles from **50.8** to **102.6 batches/s**. The checksum is identical, so the faster version gives the same results.

### 10.3 Fig. 3 — GPU utilization

<p align="center"><img src="graphs/03_gpu_utilization.png" width="80%" alt="GPU utilization"></p>

**What the graph shows:** by both measures, the GPU is idle far less after the fix. The analyzer's kernel busy share rises from **47.1 %** to **87.3 %**. nvidia-smi rises from **72.7 %** to **100 %**. nvidia-smi reads higher than the analyzer because it counts a sample period as busy if **any** kernel ran in it, so it cannot see short gaps. That is why it can show 100 % while the trace still has about 13 % of the window without a kernel.

### 10.4 Fig. 4 — nvidia-smi utilization over time

<p align="center"><img src="graphs/04_nvidia_smi_utilization_over_time.png" width="95%" alt="nvidia-smi over time"></p>

**What the graph shows:** the raw 100 ms samples from the two logs, aligned so each timed run starts at 1 s. The baseline stays at about **75–80 %** for about 3.7 s. The optimized run stays at **100 %** for about 1.9 s. (nvidia-smi repeats the same value for several samples in a row because it updates its counter less often than every 100 ms.)

### 10.5 Fig. 5 — Where the profiled window goes

<p align="center"><img src="graphs/05_profiled_window_breakdown.png" width="95%" alt="Profiled window breakdown"></p>

**What the graph shows:** the blue part (kernels running) is almost the **same length** in both versions, about 91 ms. In the baseline, **96.5 ms** of copy time comes **on top** of it, because nothing else runs during the copy. In the optimized version only **10.4 ms** of copy time is left uncovered, because **39.45 ms** of the 49.88 ms copy time runs **under** the kernels.

### 10.6 Fig. 6 — Kernel classification

<p align="center"><img src="graphs/06_kernel_classification_arithmetic_intensity.png" width="90%" alt="Arithmetic intensity"></p>

**What the graph shows:** the GEMM does about **248 floating-point operations per byte** moved, far above the ridge point of **52.9**, so it is **compute-bound**. ReLU, multiply and add do only **0.125**, and the sum **0.25**, far below the ridge, so they are **memory-bound**. Note the log scale: the GEMM's AI is about **2,000×** that of the element-wise kernels.

### 10.7 Fig. 7 — Pageable vs pinned copy

<p align="center"><img src="graphs/07_pageable_vs_pinned_copy.png" width="90%" alt="Pageable vs pinned"></p>

**What the graph shows:** copying one 67.1 MB batch takes **9.64 ms** from pageable memory but only **4.98 ms** from pinned memory (**6.96 → 13.47 GB/s, 1.94× faster**). Pageable memory needs an extra copy into a hidden pinned staging buffer first; pinned memory is read directly by the GPU's DMA engine.

---

## 11. Bottlenecks Found and Fixes Applied

| # | Bottleneck found (evidence) | Fix applied | Result |
|:-:|:--|:--|:--|
| 1 | **Pageable host memory:** the copy name says "Pageable", 9.64 ms per batch (6.96 GB/s), the largest single item (51.5 % of CUDA time) | Allocate the host batches with `pin_memory()` | Copy 9.64 → **4.98 ms** per batch (13.47 GB/s) |
| 2 | **Copy and compute strictly serial:** 0 ms overlap; GPU kernels idle for 9 gaps totalling 88.11 ms; busy only 47.1 % of the window | Two streams + double buffering: prefetch batch *i + 1* while computing batch *i* | Overlap **39.45 ms**, **0 gaps**, busy **87.3 %** |
| 3 | **Blocking `.cpu()` every batch:** the CPU waits for the GPU, so the next copy cannot be queued early | Non-blocking copy back into a pinned buffer; one `synchronize()` at the end | The pipeline stays full; total time 3.934 → **1.949 s** |
| 4 | **Three separate memory-bound element-wise kernels** (relu, mul, add) each read and write the whole 67 MB tensor: **30.5 ms, 33.6 %** of kernel time | Not fixed in this lab (further work: kernel fusion, e.g. `torch.compile`) | Noted for discussion |

---

## 12. Observations and Limitations

**Observations:**

1. The optimization made the workload **2.02× faster** with an **identical checksum**.
2. The **kernels themselves did not get faster** (90.77 vs 91.68 ms busy). All of the gain came from **hiding the copy** and **removing idle time**.
3. After the fix, one batch takes **9.74 ms**, close to its kernel time of **9.17 ms** per batch. So the program is now **limited by its kernels** (mostly the compute-bound GEMM), which is the desired state: the GPU spends its time computing, not waiting.
4. **Pinned memory alone** made each copy **1.94× faster**.
5. The ideal limit for the optimized version is about max(copy 4.98 ms, kernels 9.17 ms) = **9.17 ms per batch**, a speedup of about 19.67 ÷ 9.17 = **2.15×**. The measured **2.02×** is close. The remaining difference is the **10.4 ms** of copy time per 10 batches that was not hidden (for example, the first batch's copy can never overlap), plus launch overhead.
6. The **sum** kernel reached **490 GB/s**, above the 448 GB/s DRAM peak. It reads the tensor that the **add** kernel has just written, so part of the data is likely still in the GPU's L2 cache (32 MB on the RTX 5060 Ti). This was not measured.
7. In the baseline trace, the kernels of a batch start **0.06–0.12 ms** after its copy ends (2.67 ms for the very first batch of the profiled window). So each of the 9 idle gaps (88.11 ms in total, about 9.8 ms each) is almost entirely **the copy of the next batch**: the GPU's compute units wait while the data arrives.

**Limitations:**

| Limitation | Effect |
|:--|:--|
| Perfetto before/after screenshots not captured | The timelines are drawn from the trace files instead (Fig. 1) |
| PyTorch version and the `torch.cuda.is_available()` check not captured | The PyTorch build is unknown |
| Each version run **once** | Run-to-run variation is not known |
| nvidia-smi average depends on which samples count as "the run" | The rule used (longest block ≥ 40 %) is stated in Section 9.1 |
| Peak bandwidth and peak FP32 are spec-sheet values | Ridge point and "% of peak" are calculated, not measured |
| Windows **WDDM** driver mode (shown by nvidia-smi) | The manual notes that WDDM can limit copy/compute overlap; the overlap was still 79 % here |
| Optional `--reps 1` / `--reps 8` runs not done | The effect of the compute-to-copy ratio was not measured |
| Profiler adds a little overhead | The 10-batch window (105 ms) is slightly longer than 10 × 9.74 ms |

---

## 13. Troubleshooting

No errors appeared in the screenshots of this experiment. The manual's general guide:

| Problem | Likely cause / fix |
|:--|:--|
| `torch.cuda.is_available()` is False | Driver too old, or a CPU-only PyTorch installed. Update the driver; reinstall torch with the CUDA index URL |
| CUDA out of memory | Use a smaller batch: `--rows 8192` (or 4096) |
| No kernels in trace / CUPTI error | Update the GPU driver; close other profilers (Nsight, other Python sessions) and retry |
| Optimized is not faster | Check that the copy name says "Pinned"; make sure no other program uses the GPU; on laptops use high-performance mode and plug in the charger |
| Copy and kernels do not overlap | The GPU or driver mode (e.g. WDDM on Windows) may limit concurrency; the speedup will then be smaller. Report what you see |
| nvidia-smi log has few samples | The run was too short. Use `--batches 400` for the logging run |
| Checksums differ a lot | A stream/event line was edited. Re-copy `run_optimized()` from the provided file |

---

## 14. Important Terms

| Term | Meaning |
|:--|:--|
| **Profiling** | Recording when and for how long each part of a program runs |
| **Trace / timeline** | The recorded list of events (copies, kernels) with start time and duration |
| **`torch.profiler`** | PyTorch's profiler; saves a Chrome-trace JSON file |
| **Perfetto** | A web viewer (ui.perfetto.dev) for trace files |
| **Host-to-device (H2D) / device-to-host (D2H) copy** | Copy from CPU memory to GPU memory / back |
| **Pageable memory** | Normal CPU memory that the OS may move |
| **Pinned (page-locked) memory** | CPU memory that stays in place, so the GPU can read it directly and asynchronously |
| **DMA engine** | The GPU's hardware for copying data without using the SMs |
| **Stream** | A queue of GPU work; different streams can run at the same time |
| **Double buffering** | Two buffers, so one can be filled while the other is used |
| **CUDA event** | A marker in a stream; another stream can wait for it |
| **`non_blocking=True`** | Start the copy and return immediately (needs pinned memory) |
| **`torch.cuda.synchronize()`** | Make the CPU wait until all GPU work is finished |
| **GEMM** | General matrix multiplication (here done by a CUTLASS/cuBLAS kernel) |
| **Element-wise kernel** | Applies one operation to every element (relu, mul, add) |
| **Reduction** | Combines many values into one (here a sum per row) |
| **Arithmetic intensity** | FLOPs ÷ bytes moved |
| **Ridge point** | Peak FLOP/s ÷ peak bandwidth; separates compute-bound from memory-bound |
| **Checksum** | The sum of all results, used to show that both versions compute the same thing |

---

## 15. Viva Questions and Answers

| # | Question (manual Section 9) | Answer |
|:-:|:--|:--|
| 1 | Define GPU utilization. Why can nvidia-smi show 100 % even when the GPU is not fully efficient? | Utilization = the share of time in which the GPU is running kernels. nvidia-smi marks a sample period as busy if **any** kernel ran in it, even one that uses only a few SMs or waits on memory. Here nvidia-smi showed **100 %**, while the trace showed **87.3 %** kernel busy time and the GEMM reached only **74 %** of peak FLOP/s |
| 2 | Why is pinned memory faster than pageable memory for host-to-device transfers? | Pageable memory must first be copied by the driver into a pinned staging buffer, and then sent to the GPU. Pinned memory is read **directly** by the DMA engine, so one copy step disappears: 9.64 → 4.98 ms per batch here. It also allows **asynchronous** copies |
| 3 | Why does overlapping copy and compute need two streams, and why are two device buffers needed? | Work in one stream runs in order, so a copy and a kernel in the same stream can never overlap. With **two streams** they can run at the same time. **Two buffers** are needed because the next batch must be copied into a buffer that the current kernels are **not** reading |
| 4 | Define arithmetic intensity and ridge point. Is a GEMM always compute-bound? What if the matrix is tiny? | AI = FLOPs ÷ bytes moved; ridge point = peak FLOP/s ÷ peak bandwidth. A GEMM is **not always** compute-bound: for n × n matrices, AI ≈ 2n³ / (3n² × 4) = n/6. For n = 64 that is about 11 FLOP/byte, **below** the 52.9 ridge point, so it is memory-bound (and launch overhead dominates). Here, AI = 248 |
| 5 | After the optimization, the speedup was less than the theoretical limit. Give two reasons. | The limit is about 19.67 ÷ 9.17 = 2.15×; measured 2.02×. (1) Not all copy time could be hidden: 10.4 ms per 10 batches stayed uncovered, including the first batch's copy. (2) Overheads remain: kernel-launch time, the Windows **WDDM** driver mode, and the copy and the kernels sharing the GPU's memory bandwidth |
| 6 | Why must the checksum of the two versions match? | It proves the optimization did not change the results. A missing event could let a kernel read a half-copied buffer: the program would be faster but **wrong**. Here both checksums are **4.198830e+09** |

---

## 16. Conclusion

A GPU workload of 200 batches (67.1 MB each; GEMM + element-wise + reduction kernels) was **profiled** with `torch.profiler` and `nvidia-smi` on an **NVIDIA GeForce RTX 5060 Ti**, then **optimized** with pinned memory, two CUDA streams and double buffering.

- **Where time was lost:** in the baseline, the GPU ran kernels only **47.1 %** of the time. Copies from **pageable** memory (9.64 ms per batch) and the kernels ran **one after another**, leaving **9 idle gaps (88.11 ms)** in 10 batches.
- **Kernel classification:** the **GEMM** (AI 248 FLOP/byte, 74 % of peak FLOP/s) is **compute-bound**; ReLU, multiply, add (AI 0.125) and sum (0.25) are **memory-bound** (86–92 % of peak bandwidth). The ridge point is 52.9 FLOP/byte.
- **After the fix:** copies became **1.94× faster** (pinned), **39.45 ms** of copy time was hidden behind kernels, idle gaps dropped to **0**, kernel busy time rose to **87.3 %** (nvidia-smi **100 %**), and the total time fell from **3.934 s to 1.949 s, 2.02× faster**, with an **identical checksum**.

**Key lesson:** a GPU job can be slow even when its kernels are fast, because the GPU **waits** for data. Profiling shows exactly where the waiting happens; pinned memory and streams let the data arrive **while** the GPU is still computing. After the fix, the program is limited by its compute-bound GEMM, which is the desired state.

---

## 17. Repository Structure and Reproduction

```text
Experiment_7/
├── README.md                                          ← this report
├── screenshots/
│   ├── 01_python_3_14_10_installed.png
│   ├── 02_nvidia_smi_utilization_logging.png
│   ├── 03_baseline_run_and_profiler_table.png
│   ├── 04_analyze_trace_baseline.png
│   ├── 05_optimized_run_and_profiler_table.png
│   ├── 06_analyze_trace_baseline_and_optimized.png
│   └── 07_comparison_summary_and_output_files.png
├── src/
│   ├── gpu_workload.py                                ← baseline and optimized workload
│   └── analyze_trace.py                               ← utilization and idle-gap report
├── results/
│   ├── raw/
│   │   ├── trace_baseline.json, trace_optimized.json  ← profiler traces from the lab (unchanged)
│   │   ├── smi_baseline.csv, smi_optimized.csv        ← nvidia-smi logs from the lab (unchanged)
│   │   └── 01-06 *.txt                                ← text of the screenshots
│   ├── system_info.csv
│   ├── run_results.csv                                ← total time, per batch, throughput, checksum
│   ├── analyzer_results.csv                           ← window, busy, utilization, overlap, gaps
│   ├── kernel_times.csv                               ← per-kernel calls and times
│   ├── manual_reference.csv                           ← the manual's sample values
│   ├── kernel_classification.csv                      ← AI, labels, achieved GFLOPS / GB/s (script)
│   ├── nvidia_smi_summary.csv                         ← timed-run averages (script)
│   └── summary_metrics.csv                            ← speedup, copy speeds, overlap share (script)
├── scripts/
│   ├── run_all.bat                                    ← the lab's commands in order
│   └── generate_graphs.py                             ← matplotlib graph generator
└── graphs/                                            ← 7 generated figures
```

**Reproduce (Windows Command Prompt, from the `Experiment_7` folder):**

```bat
nvidia-smi
python --version
pip install torch --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

:: Terminal 2 (stop with Ctrl+C after each run):
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv

:: Terminal 1:
python src\gpu_workload.py --mode baseline --profile
python src\analyze_trace.py trace_baseline.json
python src\gpu_workload.py --mode optimized --profile
python src\analyze_trace.py trace_baseline.json trace_optimized.json

:: Regenerate the graphs from the lab's files in results\raw
pip install matplotlib pandas
python scripts\generate_graphs.py
```

Pick the exact `pip install torch` command for your CUDA version from pytorch.org.

---

## 18. References

1. PyTorch documentation, *torch.profiler* and *CUDA semantics* (streams, events, pinned memory, `non_blocking`).
2. NVIDIA, *CUDA C++ Programming Guide* (streams, asynchronous concurrent execution, page-locked host memory).
3. NVIDIA, *CUDA C++ Best Practices Guide* (host–device transfers, overlapping transfers with computation).
4. S. Williams, A. Waterman and D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", *Communications of the ACM*, 52(4), 2009 (arithmetic intensity, ridge point).
5. NVIDIA, *nvidia-smi* documentation (`--query-gpu`, utilization.gpu).
6. NVIDIA, *GeForce RTX 5060 Ti* product specifications (memory bandwidth, CUDA cores, boost clock).
7. *Experiment 7: Profiling and GPU Utilization*, Laboratory Manual, KLE Technological University.

---

<div align="center"><sub>Experiment 7 · Parallel Computing and GPU Programming Laboratory</sub></div>
