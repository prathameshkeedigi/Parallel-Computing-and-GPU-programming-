<div align="center">

# Experiment 8 — Mixed Precision Model Training
### FP32 vs Automatic Mixed Precision (AMP) · Batch Size Sweep · Time, Memory and Accuracy

**Course:** Parallel Computing and GPU Programming (PGC) Laboratory
**Tools:** Python 3.13.17 · PyTorch 2.14.1+cu132 · torchvision 0.29.1 · matplotlib 3.11.2 · `nvidia-smi`
**Platform:** Windows · NVIDIA GeForce RTX 5060 Ti · Dataset: MNIST

![Language](https://img.shields.io/badge/Language-Python%20%2B%20PyTorch-3776ab)
![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-1f2937)
![Speedup](https://img.shields.io/badge/AMP%20speed--up%20(batch%20128)-1.28x-16a34a)
![Memory](https://img.shields.io/badge/AMP%20memory%20saving-43--61%25-2563eb)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-f59e0b)

</div>

> **Note on numbering:** the lab manual's header says "Experiment 7: Mixed Precision Model Training". In this course it is **Experiment 8**.

---

## Abstract

A neural network is normally trained in **FP32** (32-bit floating point). **Automatic mixed precision (AMP)** runs the heavy operations, such as convolutions and matrix multiplications, in **FP16** (16-bit), which uses half the memory and can use the GPU's **Tensor Cores**. The sensitive operations and the model weights stay in FP32.

This experiment trains the **same small convolutional network** on **MNIST** for **5 epochs**, in **FP32** and with **AMP**, at batch sizes **32, 64, 128 and 256**: 8 runs in total. For each run it measures **time per epoch**, **peak GPU memory** and **test accuracy**.

Results on an **NVIDIA GeForce RTX 5060 Ti**:

- **Time:** AMP was **1.10× to 1.30× faster** at batch 64–256 (batch 128: **14.37 s → 11.24 s per epoch, 1.28×**). At batch 32 there was **no gain** (0.99×).
- **Memory:** AMP used **43–61 % less** peak GPU memory at batch 64–256 (batch 128: **832 MB → 449 MB**).
- **Accuracy:** the **best epoch** reached **98.2–99.1 %** in both modes at every batch size. The final-epoch accuracy jumps by several points from epoch to epoch in **both** modes, so a single final value is a noisy comparison.
- **Two results did not follow the manual:** (1) epoch time **increased** with batch size instead of decreasing; (2) the **first run in each Python process** reported a much higher peak memory (FP32 2,673 MB, AMP 753 MB), so the batch-32 memory values cannot be compared with the others. Both are explained in Section 12.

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
11. [Comparison](#11-comparison)
12. [Observations and Limitations](#12-observations-and-limitations)
13. [Troubleshooting](#13-troubleshooting)
14. [Important Terms](#14-important-terms)
15. [Discussion Questions and Answers](#15-discussion-questions-and-answers)
16. [Conclusion](#16-conclusion)
17. [Repository Structure and Reproduction](#17-repository-structure-and-reproduction)
18. [References](#18-references)

---

## 1. Introduction

Experiments 5–7 ran single kernels and a profiled pipeline. This experiment looks at the workload GPUs are mostly bought and rented for: **training a neural network**.

Training repeats the same three steps millions of times: **forward pass** (compute the prediction), **backward pass** (compute the gradients), **weight update**. Almost all of that work is convolutions and matrix multiplications. Two simple settings change how fast this runs and how much memory it needs:

```text
  precision :  FP32 (32 bits per number)   vs   AMP (heavy ops in FP16, 16 bits)
  batch size:  32  →  64  →  128  →  256 images processed per step
```

Both settings are free to change, so they are the first things engineers try to cut training time and cloud GPU cost.

---

## 2. Aim and Objectives

**Aim** (from the lab manual): Train a small neural network on the GPU, then reduce training time using mixed precision and batch size tuning.

**Objectives (learning outcomes):**

1. Train a small neural network on the GPU and measure **time per epoch**, **accuracy** and **GPU memory**.
2. Turn on **automatic mixed precision** in PyTorch and explain what it changes.
3. **Compare** FP32 and mixed precision using time, memory and accuracy.
4. Find the **largest batch size** that fits in GPU memory, with and without mixed precision.
5. Explain why these two techniques are used in industry to cut **training time and cloud GPU cost**.

---

## 3. Basic Concepts

### 3.1 FP32 and FP16

| | FP32 (single precision) | FP16 (half precision) |
|:--|:--|:--|
| Bits per number | 32 (1 sign, 8 exponent, 23 mantissa) | 16 (1 sign, 5 exponent, 10 mantissa) |
| Memory per number | 4 bytes | **2 bytes** |
| Largest value | about 3.4 × 10³⁸ | **65,504** |
| Smallest normal value | about 1.2 × 10⁻³⁸ | **about 6.1 × 10⁻⁵** |
| Precision | about 7 decimal digits | about 3 decimal digits |
| Tensor Cores | not used for plain FP32 | **used** (GPUs with compute capability 7.0+) |

FP16 is smaller and faster, but its **range is small**: very small gradients can become exactly zero (**underflow**), and large values can overflow.

### 3.2 Automatic mixed precision (AMP)

| Part | Precision under AMP |
|:--|:--|
| Model weights (the "master" copy the optimizer updates) | **FP32** |
| Convolutions, matrix multiplications (inside `torch.autocast`) | **FP16** |
| Sensitive operations, e.g. the loss (`cross_entropy`), sums, normalisation statistics | **FP32** |
| Gradients during the backward pass | scaled by `GradScaler` so they stay representable |

`torch.autocast("cuda", dtype=torch.float16)` picks the precision **per operation** automatically. That is the "mixed" in mixed precision.

### 3.3 Loss scaling (`GradScaler`)

```text
  loss ──× S (e.g. 65,536)──► backward pass in FP16 ──► gradients ×S (no underflow)
                                                     ──► ÷ S before the weight update
                                                     ──► skip the step if any gradient is Inf/NaN, lower S
```

1. `scaler.scale(loss).backward()` multiplies the loss by a large factor **S**, so small gradients do not become zero in FP16.
2. `scaler.step(optimizer)` divides the gradients by **S** again and updates the FP32 weights. If any gradient overflowed, the step is **skipped**.
3. `scaler.update()` adjusts **S** for the next step.

### 3.4 Batch size and epochs

| Term | Meaning (MNIST: 60,000 training images) |
|:--|:--|
| **Batch size** | Images processed in one training step (here 32, 64, 128, 256) |
| **Step** | One forward + backward + update on one batch |
| **Epoch** | One pass over all 60,000 images: 1,875 / 938 / 469 / 235 steps for batch 32 / 64 / 128 / 256 |
| **Expected effect** (manual) | Bigger batch → more work per step → GPU better used → faster epoch, but more memory |

### 3.5 The network (from `lab_common.py`)

```text
 input 1 x 28 x 28
  │ Conv 3x3, 64  + BatchNorm + ReLU                  → 64 x 28 x 28
  │ Conv 3x3, 128 + BatchNorm + ReLU + MaxPool 2      → 128 x 14 x 14
  │ Conv 3x3, 256 + BatchNorm + ReLU + MaxPool 2      → 256 x 7 x 7
  │ Conv 3x3, 256 + BatchNorm + ReLU                  → 256 x 7 x 7
  │ Adaptive average pool + Flatten                   → 256
  │ Linear 256 → 10                                   → 10 class scores
```

About **0.96 million** trainable parameters (counted from the layer sizes: the four convolutions hold 959,744 of them). Optimizer: **Adam**, learning rate 0.001. Loss: **cross-entropy**.

---

## 4. Experimental Setup

### 4.1 Environment (Table 1 of the manual)

| Item | Value |
|:--|:--|
| GPU name | **NVIDIA GeForce RTX 5060 Ti** |
| GPU memory | **15.93 GB** (16,311 MiB) |
| Compute capability | **12.0** (not printed in this lab; the same GPU model reported 12.0 in Experiment 6) |
| Tensor Cores available? | **Yes** (compute capability 7.0 or higher) |
| PyTorch version | **2.14.1+cu132** (CUDA 13.2 build) |
| torchvision / matplotlib | 0.29.1+cu132 / 3.11.2 |
| Python / pip | **3.13.17** / 26.2.2, in a virtual environment `.venv` |
| NVIDIA driver | **610.88** (WDDM), CUDA 13.3 reported by the driver |
| Dataset used | **MNIST** (60,000 training + 10,000 test images, 28 × 28, 1 channel) |
| Epochs per run | 5 (epoch 1 is a warm-up and is left out of the average) |
| Working folder | `C:\Users\PowerX\Documents\Experiment8` |
| Date | 30 November 2026 (12:30 – 13:00) |
| CPU model | Not captured |

Full list: [`results/system_info.csv`](results/system_info.csv).

### 4.2 Manual vs actual

| Item | Manual | Actual | Effect |
|:--|:--|:--|:--|
| Dataset | CIFAR-10 (MNIST allowed for a faster run) | **MNIST** | Easier task; accuracy around 98–99 % |
| Folder | `exp7` | `Experiment8` | None |
| Step 0 check script | prints GPU name, compute capability, memory, Tensor Cores | shorter: PyTorch version, CUDA, GPU name, memory | Compute capability not printed |
| Step 2 (`step2_fp32.py`, FP32 at batch 128) | one run | an **earlier single FP32 run at batch 128** is visible only as its result line (its command is not in the screenshots) | Kept in `results.csv` as row 1 |
| Steps 2–4 | `step2_fp32.py`, `step3_amp.py`, `step4_batch_sweep.py` | **`baseline.py`** (FP32 at 32/64/128/256) and **`amp_train.py`** (AMP at 32/64/128/256) | Same `run_experiment()`; FP32 and AMP each ran in their **own** Python process |
| Step 3 Part A (`step3_see_autocast.py`) | show weights FP32, output FP16 | **not done** | Explained in Section 3.2 instead |
| Step 4 extended sweep (512, 1024, 2048, …) | until out of memory | **not done** | Largest batch that fits is not known (Table 4) |
| Step 5 (`step5_compare.py`) | table, speed-up, memory saving, largest batch, 2-panel chart | **`compare.py`**: table, `comparison.csv`, 3-panel chart | Speed-up and memory saving calculated by [`scripts/generate_graphs.py`](scripts/generate_graphs.py) |
| `nvidia-smi -l 1` screenshot during training | in the submission checklist | **not captured** | Live utilisation not recorded |

---

## 5. Methodology and Workflow

```mermaid
flowchart LR
    S[PowerShell<br/>python, pip, nvidia-smi] --> V[.venv activated<br/>package + CUDA check]
    V --> Z[step0_check.py]
    Z --> C[lab_common.py<br/>downloads MNIST]
    C --> F[baseline.py<br/>FP32 x 4 batch sizes]
    F --> A[amp_train.py<br/>AMP x 4 batch sizes]
    A --> R[compare.py<br/>table + chart]
    style F fill:#DBEAFE
    style A fill:#FEF3C7
```

**What one call of `run_experiment(use_amp, batch_size)` does** (the same for all 8 runs):

1. Sets the random seed to 0, empties the memory cache, records the memory already in use (`base_mem`, mainly the dataset on the GPU) and resets the peak-memory counter.
2. Builds a fresh network, the Adam optimizer and a `GradScaler` (switched off for FP32).
3. For each of the **5 epochs**:
   - shuffles the 60,000 training images **on the GPU** (`torch.randperm`);
   - for each batch: forward pass inside `torch.autocast(enabled=use_amp)`, scaled backward pass, optimizer step;
   - `torch.cuda.synchronize()` before and after, so the epoch time contains all GPU work;
   - evaluates **test accuracy** on the 10,000 test images (not part of the epoch time).
4. Reports: **average epoch time of epochs 2–5** (epoch 1 is a warm-up), total time of all 5 epochs, **final test accuracy** (after epoch 5) and **peak memory** = `max_memory_allocated − base_mem`.
5. `save_result()` appends one row to `results.csv`.

**Why the whole dataset sits on the GPU:** the images are loaded once and kept in GPU memory, so the CPU data loader cannot slow the training. The measured time is GPU training time only.

The 11 screenshots were renamed in execution order and saved in [`screenshots/`](screenshots); the program output was typed into [`results/raw/`](results/raw) and the 40 per-epoch lines into [`results/epoch_log.csv`](results/epoch_log.csv).

---

## 6. Environment Preparation

| Step | Command | Purpose | Result |
|:-:|:--|:--|:--|
| 1 | `python --version`, `python -m pip --version` | Check Python | Python 3.13.17, pip 26.2.2 |
| 2 | `nvidia-smi` | Check the GPU and driver | RTX 5060 Ti, 16,311 MiB, driver 610.88, CUDA 13.3 |
| 3 | `.\.venv\Scripts\Activate.ps1` | Activate the virtual environment | **Blocked** (`UnauthorizedAccess`: script execution disabled) |
| 4 | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then step 3 again | Allow scripts in this PowerShell window only | `(.venv)` active |
| 5 | `python -c "import torch, torchvision, matplotlib; ..."` | Check packages and CUDA | PyTorch 2.14.1+cu132, CUDA available: True |
| 6 | `python -c "...torch.version.cuda"` | CUDA version PyTorch was built with | 13.2 |
| 7 | `@' ... '@ \| Set-Content -Encoding UTF8 step0_check.py`, then `python step0_check.py` | Step 0 check | GPU found, 15.93 GB |

<p align="center">
  <img src="screenshots/01_python_pip_and_nvidia_smi.png" width="85%" alt="Python, pip and nvidia-smi"><br>
  <em>01 — <code>python --version</code>, <code>pip --version</code>, <code>nvidia-smi</code> (driver 610.88, RTX 5060 Ti, 16,311 MiB).</em>
</p>

<p align="center">
  <img src="screenshots/02_venv_activation_and_package_versions.png" width="85%" alt="venv and package versions"><br>
  <em>02 — Execution policy set for this window, <code>.venv</code> activated, PyTorch / torchvision / matplotlib versions, CUDA available.</em>
</p>

<p align="center">
  <img src="screenshots/03_package_check_and_step0_check.png" width="85%" alt="step0 check"><br>
  <em>03 — <code>step0_check.py</code> written with a PowerShell here-string and run.</em>
</p>

---

## 7. The Programs

Full source: [`src/`](src) — `step0_check.py`, `lab_common.py`, `baseline.py`, `amp_train.py`, `compare.py`.

### 7.1 `lab_common.py`: data, network, training function

Written with a PowerShell here-string (screenshots 04–07). Identical to the manual's version except `DATASET = "MNIST"` and the default `in_ch=1` in `Net`.

<p align="center">
  <img src="screenshots/04_lab_common_part1_data_loading.png" width="60%" alt="lab_common part 1"><br>
  <em>04 — Part 1: settings (<code>DATASET = "MNIST"</code>, <code>EPOCHS = 5</code>) and loading the whole dataset onto the GPU.</em>
</p>

The key lines of the training loop:

```python
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)      # does nothing when use_amp=False

for i in range(0, n, batch_size):
    idx = order[i:i + batch_size]
    x, y = train_x[idx], train_y[idx]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        loss = F.cross_entropy(model(x), y)                  # convs in FP16, loss in FP32
    scaler.scale(loss).backward()                            # scaled backward pass
    scaler.step(optimizer)                                   # unscale, skip if Inf/NaN, update
    scaler.update()                                          # adjust the scale factor
```

**FP32 and AMP run the identical code.** The only difference is `use_amp`: with `False`, `autocast` and `GradScaler` are switched off.

<p align="center">
  <img src="screenshots/05_lab_common_part2_network_and_evaluate.png" width="55%" alt="lab_common part 2">
  <img src="screenshots/06_lab_common_part3_training_function.png" width="60%" alt="lab_common part 3"><br>
  <em>05 — The network and <code>evaluate()</code>. 06 — <code>run_experiment()</code>: autocast, GradScaler, timing and peak memory.</em>
</p>

<p align="center">
  <img src="screenshots/07_lab_common_part4_save_and_mnist_download.png" width="85%" alt="lab_common part 4"><br>
  <em>07 — <code>save_result()</code>; <code>python lab_common.py</code> downloads MNIST (the 100.0% lines).</em>
</p>

### 7.2 `baseline.py` and `amp_train.py`: the batch-size sweeps

```python
from lab_common import run_experiment, save_result

for batch_size in [32, 64, 128, 256]:
    result = run_experiment(use_amp=False, batch_size=batch_size)   # amp_train.py: use_amp=True
    save_result(result)
```

These two scripts do the manual's Steps 2, 3 and 4 together. **Each script is a separate Python process**, which matters for the memory readings (Section 12).

### 7.3 `compare.py`

Reads `results.csv` (keeping the **latest** row for each mode and batch size), prints the comparison table, and writes `comparison.csv` and a 3-panel chart (`comparison.png`, kept as [`results/raw/comparison_from_lab.png`](results/raw/comparison_from_lab.png)).

---

## 8. Runs and Output

### 8.1 FP32 sweep (`python baseline.py`)

```text
Starting FP32 with batch size 32
[FP32] batch=32 epoch 1/5 time=13.13s loss=0.105 test acc=98.36%
...
[FP32] batch=32 epoch 5/5 time=12.47s loss=0.008 test acc=98.34%
Result: {'mode': 'FP32', 'batch_size': 32, 'avg_epoch_s': 12.47, 'total_s': 63.02, 'final_acc': 98.34, 'peak_mem_mb': 2673}
Result: {'mode': 'FP32', 'batch_size': 64, 'avg_epoch_s': 12.09, 'total_s': 60.69, 'final_acc': 97.93, 'peak_mem_mb': 784}
Result: {'mode': 'FP32', 'batch_size': 128, 'avg_epoch_s': 14.37, 'total_s': 72.36, 'final_acc': 96.15, 'peak_mem_mb': 832}
Result: {'mode': 'FP32', 'batch_size': 256, 'avg_epoch_s': 21.57, 'total_s': 108.39, 'final_acc': 96.78, 'peak_mem_mb': 1381}
All FP32 experiments completed!
```

<p align="center">
  <img src="screenshots/08_fp32_batch_sweep_baseline_py.png" width="85%" alt="FP32 sweep"><br>
  <em>08 — FP32 at batch 32, 64, 128, 256 (every epoch line). The top line is the result of the earlier single FP32 run at batch 128.</em>
</p>

### 8.2 AMP sweep (`python amp_train.py`)

```text
Result: {'mode': 'AMP', 'batch_size': 32, 'avg_epoch_s': 12.59, 'total_s': 64.73, 'final_acc': 98.11, 'peak_mem_mb': 753}
Result: {'mode': 'AMP', 'batch_size': 64, 'avg_epoch_s': 11.01, 'total_s': 55.53, 'final_acc': 93.75, 'peak_mem_mb': 449}
Result: {'mode': 'AMP', 'batch_size': 128, 'avg_epoch_s': 11.24, 'total_s': 57.11, 'final_acc': 94.51, 'peak_mem_mb': 449}
Result: {'mode': 'AMP', 'batch_size': 256, 'avg_epoch_s': 16.61, 'total_s': 84.26, 'final_acc': 98.4, 'peak_mem_mb': 539}
All AMP experiments completed!
```

<p align="center">
  <img src="screenshots/09_amp_batch_sweep_amp_train_py.png" width="85%" alt="AMP sweep"><br>
  <em>09 — AMP at batch 32, 64, 128, 256 (every epoch line).</em>
</p>

### 8.3 Comparison (`python compare.py`)

```text
Batch     FP32 Time      AMP Time       FP32 Acc       AMP Acc
32        12.47          12.59          98.34          98.11
64        12.09          11.01          97.93          93.75
128       14.37          11.24          96.15          94.51
256       21.57          16.61          96.78          98.4
```

<p align="center">
  <img src="screenshots/10_compare_py_code.png" width="60%" alt="compare.py code">
  <img src="screenshots/11_compare_py_output.png" width="70%" alt="compare.py output"><br>
  <em>10–11 — <code>compare.py</code> and its output table.</em>
</p>

The full text of every run is in [`results/raw/08_09_11_training_and_compare_output.txt`](results/raw/08_09_11_training_and_compare_output.txt).

---

## 9. Consolidated Results

### 9.1 Table 2: FP32 vs mixed precision (batch size 128)

| Metric | FP32 | AMP | Change (AMP vs FP32) |
|:--|--:|--:|:--|
| Average time per epoch (s) | **14.37** | **11.24** | −3.13 s (−21.8 %) |
| Total training time, 5 epochs (s) | 72.36 | 57.11 | −15.25 s (−21.1 %) |
| Final test accuracy (%) | 96.15 | 94.51 | −1.64 points (see 9.4) |
| Best epoch test accuracy (%) | 98.63 | 98.68 | +0.05 points |
| Peak GPU memory (MB) | **832** | **449** | −383 MB (**−46 %**) |
| **Speed-up (FP32 time / AMP time)** | | | **1.28×** |

`results.csv` also holds an **earlier** FP32 run at batch 128 (15.22 s per epoch, 92.28 %, 2,673 MB). As in `compare.py`, the **later** sweep row is used. The difference between the two FP32 runs (15.22 vs 14.37 s, about 6 %) gives an idea of the run-to-run variation.

### 9.2 Table 3: batch size sweep

| Batch size | FP32 time (s) | FP32 mem (MB) | FP32 acc (%) | AMP time (s) | AMP mem (MB) | AMP acc (%) | AMP speed-up | AMP memory saving |
|:-:|--:|--:|--:|--:|--:|--:|:-:|:-:|
| 32 | 12.47 | 2,673 \* | 98.34 | 12.59 | 753 \* | 98.11 | **0.99×** | (72 % \*) |
| 64 | 12.09 | 784 | 97.93 | **11.01** | **449** | 93.75 | **1.10×** | **43 %** |
| 128 | 14.37 | 832 | 96.15 | 11.24 | 449 | 94.51 | **1.28×** | **46 %** |
| 256 | 21.57 | 1,381 | 96.78 | 16.61 | 539 | 98.40 | **1.30×** | **61 %** |

No run ran out of memory. \* **First run in its Python process:** these peak-memory values include one-time memory and cannot be compared with the other rows (Section 12).

Data: [`results/results.csv`](results/results.csv), [`results/comparison.csv`](results/comparison.csv), [`results/summary_metrics.csv`](results/summary_metrics.csv).

### 9.3 Table 4: largest batch size that fits in GPU memory

| Mode | Largest batch size that fits | Peak memory at that size (MB) |
|:--|:--|--:|
| FP32 | **≥ 256** (largest size tested; the 512+ sweep was not run) | 1,381 |
| AMP | **≥ 256** (largest size tested; the 512+ sweep was not run) | 539 |

The real limit was not reached: the biggest run used only **1.4 GB** of the 16 GB GPU. Since AMP needed **39 %** of FP32's memory at batch 256, AMP would be expected to fit a larger batch than FP32, but this was **not measured**.

### 9.4 Accuracy: best epoch vs final epoch

| Batch | FP32 final | FP32 best | AMP final | AMP best |
|:-:|--:|--:|--:|--:|
| 32 | 98.34 | 99.12 | 98.11 | 99.08 |
| 64 | 97.93 | 98.76 | 93.75 | 98.55 |
| 128 | 96.15 | 98.63 | 94.51 | 98.68 |
| 256 | 96.78 | 98.22 | 98.40 | 98.40 |

The **best** accuracies of FP32 and AMP differ by at most **0.21 points** at each batch size. The **final** values differ more (−4.18 to +1.62 points) because test accuracy jumps between epochs in **both** modes. For example, FP32 at batch 256 fell to **91.09 %** at epoch 3 and recovered to 98.22 % at epoch 4. With only 5 epochs and no learning-rate decay, the last epoch is a noisy measure.

---

## 10. Performance Analysis

All graphs are made with **matplotlib** by [`scripts/generate_graphs.py`](scripts/generate_graphs.py) from [`results/results.csv`](results/results.csv) and [`results/epoch_log.csv`](results/epoch_log.csv).

### 10.1 Fig. 1 — Time per epoch

<p align="center"><img src="graphs/01_time_per_epoch_fp32_vs_amp.png" width="85%" alt="Time per epoch"></p>

**What the graph shows:** AMP (orange) is faster than FP32 (blue) at batch 64, 128 and 256, and equal at batch 32. The fastest of all 8 runs is **AMP at batch 64, 11.01 s** per epoch. Both modes get **slower** as the batch grows beyond 64, which is the opposite of what the manual expects (Section 12).

### 10.2 Fig. 2 — AMP speed-up

<p align="center"><img src="graphs/02_amp_speedup_by_batch_size.png" width="75%" alt="AMP speed-up"></p>

**What the graph shows:** the gain from AMP **grows with the batch size**: 0.99× at 32, 1.10× at 64, 1.28× at 128 and 1.30× at 256. With small batches, each convolution is small, so the time per step is dominated by fixed costs (launching kernels, the optimizer step, Python) that FP16 does not make faster. With bigger batches, more of the time is spent in the convolutions themselves, which FP16 and the Tensor Cores speed up.

### 10.3 Fig. 3 — Peak GPU memory

<p align="center"><img src="graphs/03_peak_gpu_memory.png" width="85%" alt="Peak memory"></p>

**What the graph shows:** at batch 64–256, AMP needs **43–61 % less** memory, because the activations saved for the backward pass are stored in FP16 (2 bytes instead of 4). Memory grows with the batch size in FP32 (784 → 832 → 1,381 MB) more than in AMP (449 → 449 → 539 MB). The hatched bars at batch 32 are the **first run of each Python process** and include one-time memory, so they are not comparable.

### 10.4 Fig. 4 — Test accuracy after each epoch

<p align="center"><img src="graphs/04_test_accuracy_per_epoch.png" width="100%" alt="Accuracy per epoch"></p>

**What the graph shows:** in both modes, accuracy reaches about **98–99 %** within 2–4 epochs and then moves up and down by a few points from epoch to epoch. The dips (FP32 batch 256 at epoch 3, AMP batch 64 and 128 at epoch 5) happen in **both** precisions, so they come from training noise, not from FP16.

### 10.5 The lab's own chart (`compare.py`)

<p align="center"><img src="results/raw/comparison_from_lab.png" width="100%" alt="comparison.png from the lab"></p>

The chart produced in the lab by `compare.py`, kept unchanged. It shows the same numbers as Figs. 1, 3 and the final accuracies of Table 3.

---

## 11. Comparison

| | FP32 | AMP (mixed precision) |
|:--|:--|:--|
| Weights stored in | FP32 | FP32 |
| Convolutions / matrix multiplications | FP32 | **FP16** (Tensor Cores) |
| Loss scaling | not needed | `GradScaler` |
| Time per epoch, batch 128 | 14.37 s | **11.24 s (1.28× faster)** |
| Peak memory, batch 128 | 832 MB | **449 MB (−46 %)** |
| Best accuracy, batch 128 | 98.63 % | 98.68 % |
| Fastest setting found | batch 64: 12.09 s | **batch 64: 11.01 s** |
| Code change | — | `enabled=use_amp` in `autocast` and `GradScaler` |

**Mixed precision vs batch size:** switching on AMP saved time at every batch size from 64 up. Increasing the batch size **did not** save time on this GPU and dataset: from batch 64 to 256 the FP32 epoch time went from 12.09 s to 21.57 s.

---

## 12. Observations and Limitations

**Observations:**

1. AMP was **1.10–1.30× faster** than FP32 at batch 64–256, and gave **no gain at batch 32** (0.99×).
2. AMP used **43–61 % less** peak GPU memory at batch 64–256.
3. The best-epoch accuracy of AMP was within **0.21 points** of FP32 at every batch size: **FP16 did not hurt accuracy**.
4. **Epoch time increased with batch size** (against the manual's expectation). In images per second, FP32 processed 4,812 / 4,963 / 4,175 / 2,782 images/s at batch 32 / 64 / 128 / 256, so the GPU did **less** work per second with bigger batches. The cause was **not identified** from this data: the GPU was not profiled and `nvidia-smi` was not recorded during training. Possible reasons to check with a profiler are the convolution algorithms cuDNN selects for these particular shapes (`cudnn.benchmark = True`) and the 28 × 28 MNIST images being very small for a 256-channel network.
5. **The first run in each Python process reports a much higher peak memory.** The earlier single FP32 run at batch 128 and the FP32 batch-32 run (each the first run in its process) both reported exactly **2,673 MB**, although their batch sizes differ by 4×. The FP32 runs that followed in the same process needed only 784–1,381 MB, and AMP showed the same pattern (753 MB first, then 449 MB). So about 1.9 GB (FP32) or 0.3 GB (AMP) is a **one-time cost** of the first run, for example the cuDNN algorithm search and library workspaces created on first use. `base_mem` is read **before** they exist in the first run, so they are counted only there. The exact part was not measured.
6. Final-epoch accuracy is noisy; Table 9.4 shows the best epoch as well.

**Limitations:**

| Limitation | Effect |
|:--|:--|
| MNIST instead of CIFAR-10 | A much easier and smaller task; the speed-up and batch-size effects may differ on CIFAR-10 |
| Each setting run **once** | Run-to-run variation not known (the two FP32 batch-128 runs differ by about 6 %) |
| Batch-32 memory values include one-time start-up memory | Memory saving at batch 32 (72 %) is not a fair comparison |
| Extended batch sweep (512, 1024, …) not run | Largest batch that fits is unknown (Table 4) |
| Step 3 Part A (autocast dtype check) not run | FP16 outputs inside autocast were not shown directly |
| `nvidia-smi -l 1` during training not captured | GPU utilisation during training not recorded |
| Compute capability not printed | Taken from Experiment 6 (same GPU model) |
| No profiler | The batch-size slowdown is unexplained |
| Only 5 epochs, no learning-rate schedule | Final accuracy fluctuates by several points |

---

## 13. Troubleshooting

### 13.1 Seen during this experiment

| What was seen | Screenshot | Explanation and fix |
|:--|:-:|:--|
| `FullyQualifiedErrorId : UnauthorizedAccess` when running `.\.venv\Scripts\Activate.ps1` | 02 | PowerShell's execution policy blocks scripts. **Fixed** with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, which allows scripts only in the current window |
| `lab_common.py` printed four `100.0%` lines | 07 | Normal: the progress of the four MNIST files being downloaded into `.\data` |
| Files written with `@' ... '@ \| Set-Content -Encoding UTF8 file.py` | 03–11 | In Windows PowerShell 5.1 this writes a UTF-8 **byte-order mark** at the start of the file. Python reads it without problems |

### 13.2 General guide (from the manual)

| Problem | What to do |
|:--|:--|
| `CUDA available: False` | A CPU-only PyTorch is installed. Install the CUDA build from pytorch.org and update the NVIDIA driver |
| Dataset download fails | The lab may have no internet. Copy the instructor's `data` folder next to the scripts |
| CUDA out of memory at batch 32 to 256 | Close other GPU programs, or set `DATASET = "MNIST"` |
| AMP is not faster | The GPU may not have Tensor Cores, or the batch is too small to keep the GPU busy (seen here at batch 32). Report what you see |
| Times change a lot between runs | Do not run other heavy programs at the same time; repeat and report the lower time |
| Runs take too long | Set `EPOCHS = 3` in `lab_common.py` (all runs must use the same value) |

---

## 14. Important Terms

| Term | Meaning |
|:--|:--|
| **FP32 / FP16** | 32-bit / 16-bit floating-point numbers |
| **Mixed precision** | Using FP16 for the heavy operations and FP32 where precision matters |
| **AMP** | Automatic mixed precision: PyTorch chooses the precision of each operation |
| **`torch.autocast`** | The context in which AMP is active |
| **Tensor Cores** | GPU units that multiply FP16 matrices much faster than the normal FP32 units |
| **Underflow / overflow** | A number too small (becomes 0) / too large (becomes Inf) for the format |
| **`GradScaler`** | Scales the loss up before the backward pass and the gradients down before the update |
| **Master weights** | The FP32 copy of the weights that the optimizer updates |
| **Epoch** | One pass over the whole training set |
| **Batch size** | Images per training step |
| **Forward / backward pass** | Computing the prediction / computing the gradients |
| **Peak memory allocated** | The most GPU memory PyTorch's tensors used at one time (`max_memory_allocated`) |
| **Warm-up epoch** | Epoch 1, left out of the average because the GPU is still selecting algorithms |
| **`cudnn.benchmark`** | Lets cuDNN try several convolution algorithms and keep the fastest for each shape |
| **Test accuracy** | Share of the 10,000 test images classified correctly |

---

## 15. Discussion Questions and Answers

| # | Question (manual Section 6) | Answer |
|:-:|:--|:--|
| 1 | Which gave the bigger benefit on your GPU: mixed precision or increasing the batch size? | **Mixed precision.** AMP cut the epoch time by up to 1.30× (batch 256: 21.57 → 16.61 s; batch 128: 14.37 → 11.24 s). Increasing the batch size made training **slower** here: FP32 went from 12.09 s (batch 64) to 21.57 s (batch 256). The best setting, AMP at batch 64 (11.01 s), was **1.31×** faster than the manual's FP32 baseline at batch 128 (14.37 s) |
| 2 | Why did accuracy stay almost the same even though many calculations were done in FP16? | The weights are kept and updated in **FP32**, only the convolutions and matrix multiplications run in FP16, and sensitive steps such as the loss stay in FP32. The gradients are protected by loss scaling. The best accuracies of FP32 and AMP were within 0.21 points (e.g. 98.63 vs 98.68 % at batch 128) |
| 3 | What is the job of `GradScaler`? What could go wrong in FP16 training without it? | It multiplies the loss by a large factor before the backward pass, so small gradients stay above FP16's smallest value, divides them back before the update, and skips steps whose gradients overflowed. Without it, many small gradients would **underflow to zero**, those weights would stop learning, and accuracy could drop or training could stall |
| 4 | Why does a very small batch size (32) use the GPU poorly, even though it uses the least memory? | Each step does very little work (32 small images), so the GPU's thousands of cores are only partly used, and the fixed cost of every step (kernel launches, optimizer step, Python) is paid **1,875 times** per epoch. That is also why AMP gave no gain at batch 32 (0.99×). On this setup, however, batch 32 was **not** slower than larger batches (12.47 s vs 14.37 s at 128), which is listed as an open observation |
| 5 | If you rent a cloud GPU at a fixed cost per hour, how would these results reduce your cost? | Cost = hours × price, so a shorter run costs proportionally less. At batch 128, 5 epochs take 72.36 s in FP32 and 57.11 s with AMP: **21 % less GPU time and 21 % less cost**. For 100 such runs that is 2.01 h vs 1.59 h; at ₹100 per GPU-hour, ₹201 vs ₹159. Using AMP at batch 64 (55.53 s) instead of FP32 at batch 256 (108.39 s) would **halve** the cost. AMP's lower memory also allows a cheaper GPU with less memory |

---

## 16. Conclusion

The same small CNN was trained on **MNIST** for 5 epochs in **FP32** and with **automatic mixed precision**, at batch sizes 32–256, on an **NVIDIA GeForce RTX 5060 Ti**.

- **Time:** mixed precision made training **1.10–1.30× faster** at batch 64–256 (batch 128: **14.37 → 11.24 s per epoch, 1.28×**) and gave no gain at batch 32.
- **Memory:** AMP used **43–61 % less** peak GPU memory (batch 128: **832 → 449 MB**).
- **Accuracy:** **unaffected**: the best-epoch accuracy of AMP was within 0.21 points of FP32 at every batch size (about 98.2–99.1 %).
- **Batch size:** on this setup, larger batches made each epoch **slower**, and the largest batch that fits was not reached (256 used only 1.4 GB). The first run in each process also reports one-time memory, which must be kept in mind when reading peak-memory numbers.

**Key lesson:** mixed precision is an almost free speed-up and memory saving on a Tensor Core GPU: one flag in `autocast` and `GradScaler`, with no loss of accuracy. Batch size must be **measured** on the actual GPU and model rather than assumed: here, the fastest setting was AMP at a **moderate** batch of 64.

---

## 17. Repository Structure and Reproduction

```text
Experiment_8/
├── README.md                                     ← this report
├── screenshots/                                  ← 11 screenshots, in execution order
│   ├── 01_python_pip_and_nvidia_smi.png
│   ├── 02_venv_activation_and_package_versions.png
│   ├── 03_package_check_and_step0_check.png
│   ├── 04_lab_common_part1_data_loading.png
│   ├── 05_lab_common_part2_network_and_evaluate.png
│   ├── 06_lab_common_part3_training_function.png
│   ├── 07_lab_common_part4_save_and_mnist_download.png
│   ├── 08_fp32_batch_sweep_baseline_py.png
│   ├── 09_amp_batch_sweep_amp_train_py.png
│   ├── 10_compare_py_code.png
│   └── 11_compare_py_output.png
├── src/
│   ├── step0_check.py                            ← Step 0: GPU and PyTorch check
│   ├── lab_common.py                             ← data, network, run_experiment(), save_result()
│   ├── baseline.py                               ← FP32 at batch 32 / 64 / 128 / 256
│   ├── amp_train.py                              ← AMP  at batch 32 / 64 / 128 / 256
│   └── compare.py                                ← comparison table, comparison.csv, chart
├── results/
│   ├── results.csv                               ← written in the lab (9 rows)
│   ├── comparison.csv                            ← written in the lab by compare.py
│   ├── epoch_log.csv                             ← all 40 epoch lines (from screenshots 08-09)
│   ├── system_info.csv
│   ├── summary_metrics.csv                       ← speed-ups, memory savings, best accuracy (script)
│   └── raw/                                      ← screenshot text + comparison_from_lab.png
├── scripts/
│   ├── run_all.ps1                               ← the lab's commands in order
│   └── generate_graphs.py                        ← matplotlib graph generator
└── graphs/                                       ← 4 generated figures
```

**Reproduce (Windows PowerShell, from the `Experiment_8\src` folder):**

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install torch torchvision matplotlib --index-url https://download.pytorch.org/whl/cu132

python step0_check.py
python lab_common.py        # downloads MNIST
python baseline.py          # FP32 sweep
python amp_train.py         # AMP sweep
python compare.py

# Regenerate the report graphs (from the Experiment_8 folder)
pip install pandas
python ..\scripts\generate_graphs.py
```

Delete `results.csv` before a fresh set of runs, because `save_result()` appends to it. Pick the right PyTorch build for your CUDA version on pytorch.org.

---

## 18. References

1. P. Micikevicius et al., "Mixed Precision Training", *International Conference on Learning Representations (ICLR)*, 2018.
2. PyTorch documentation, *Automatic Mixed Precision package — torch.amp* (`autocast`, `GradScaler`).
3. PyTorch documentation, *CUDA semantics* (memory management, `max_memory_allocated`) and *torch.backends.cudnn* (`benchmark`).
4. NVIDIA, *Train With Mixed Precision* (Deep Learning Performance Guide) and *Tensor Cores* documentation.
5. IEEE 754-2019, *Standard for Floating-Point Arithmetic* (binary16 and binary32 formats).
6. Y. LeCun, C. Cortes and C. J. C. Burges, *The MNIST Database of Handwritten Digits*.
7. *Experiment 7 (course Experiment 8): Mixed Precision Model Training*, Laboratory Manual, KLE Technological University.

---

<div align="center"><sub>Experiment 8 · Parallel Computing and GPU Programming Laboratory</sub></div>
