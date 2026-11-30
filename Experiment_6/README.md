<div align="center">

# Experiment 6 — Memory Optimization in CUDA
### Coalesced vs Uncoalesced Matrix Transpose · Naive Matrix Multiplication · Execution-Time Comparison

**Course:** Parallel Computing and GPU Programming (PGC) Laboratory
**Tools:** CUDA C++ (`nvcc -O2 -arch=sm_120`, CUDA 13.4) · MSVC `cl.exe` (Visual Studio 2026 Developer Command Prompt)
**Platform:** Windows · NVIDIA GeForce RTX 5060 Ti

![Language](https://img.shields.io/badge/Language-CUDA%20C%2B%2B-76b900)
![GPU](https://img.shields.io/badge/GPU-RTX%205060%20Ti-1f2937)
![Speedup](https://img.shields.io/badge/Coalesced%20speedup-1.89x-16a34a)
![Bandwidth](https://img.shields.io/badge/Coalesced%20bandwidth-320.9%20GB%2Fs-2563eb)
![Validation](https://img.shields.io/badge/All%20results-PASS-16a34a)

</div>

---

## Abstract

A GPU reads and writes its global memory in **wide blocks**. When the 32 threads of a warp touch **neighbouring addresses**, the hardware serves them with a few wide transactions (**coalesced** access). When the addresses are **far apart**, the warp needs many separate transactions and most of the fetched bytes are wasted (**uncoalesced** access).

This experiment measures that effect with a **matrix transpose** of a 4096 × 4096 matrix, written two ways:

- **Uncoalesced (naive):** each thread copies one element directly. The read is coalesced, but the **write is strided** (addresses 4096 floats apart).
- **Coalesced:** each block first loads a **32 × 32 tile into shared memory**, then writes it out transposed, so **both** the read and the write are coalesced.

It also runs a **naive matrix multiplication** (1024 × 1024) to show a kernel that is limited by global-memory traffic.

Results on an **NVIDIA GeForce RTX 5060 Ti** (one run, CUDA events):

- **Uncoalesced transpose:** 0.791 ms · **169.6 GB/s** · PASS
- **Coalesced transpose:** 0.418 ms · **320.9 GB/s** · PASS
- **Speedup (uncoalesced / coalesced): 1.89×.** The coalesced kernel reached **72 %** of the GPU's 448 GB/s peak bandwidth, the uncoalesced one **38 %**.
- **Naive matrix multiplication:** 1.362 ms · **1576.8 GFLOPS** · PASS, which is only **6.7 %** of the GPU's FP32 peak (about 23.7 TFLOP/s).
- The first compile failed with an error about `cudaEventCreate`. The source was edited (variable names changed) and the second compile succeeded.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Aim and Objectives](#2-aim-and-objectives)
3. [Basic Concepts](#3-basic-concepts)
4. [Experimental Setup](#4-experimental-setup)
5. [Methodology and Workflow](#5-methodology-and-workflow)
6. [Environment Preparation](#6-environment-preparation)
7. [The Program (exp6.cu)](#7-the-program-exp6cu)
8. [Build and Run](#8-build-and-run)
9. [Consolidated Results](#9-consolidated-results)
10. [Performance Analysis](#10-performance-analysis)
11. [Comparison](#11-comparison)
12. [Observations and Limitations](#12-observations-and-limitations)
13. [Troubleshooting and Issues Encountered](#13-troubleshooting-and-issues-encountered)
14. [Important Terms](#14-important-terms)
15. [Viva Questions and Answers](#15-viva-questions-and-answers)
16. [Conclusion](#16-conclusion)
17. [Repository Structure and Reproduction](#17-repository-structure-and-reproduction)
18. [References](#18-references)

---

## 1. Introduction

In Experiments 1 and 5 the CUDA kernels were judged by **how fast they compute**. Many GPU kernels, however, do very little arithmetic per byte: they spend most of their time **moving data** between the GPU's global memory and its cores. For such kernels, **how** the threads access memory matters more than how many threads there are.

A matrix transpose is the classic example. It does **no arithmetic at all**: every element is read once and written once.

```text
   in (row-major)                 out = transpose(in)
   row r, column c  ───────────►  row c, column r
   index r*N + c                  index c*N + r
```

Reading **along a row** visits neighbouring addresses. Writing **down a column** jumps N elements at every step. The experiment shows how much time that jump costs, and how a **shared-memory tile** removes it.

---

## 2. Aim and Objectives

**Aim** (from the lab manual): To study how the global-memory access pattern of a CUDA kernel affects its performance, by comparing an uncoalesced and a coalesced matrix transpose, running a naive matrix multiplication, and comparing the execution times measured on the GPU.

**Objectives (learning outcomes):**

1. Explain what **memory coalescing** is and why it matters for global-memory bandwidth.
2. Write and launch **2D CUDA kernels** with `dim3` grids and blocks.
3. Use **shared memory** to turn a strided access into a coalesced one.
4. Time kernels with **CUDA events**, and compute **bandwidth (GB/s)** and **GFLOPS**.
5. **Verify** GPU results against a CPU reference.

---

## 3. Basic Concepts

### 3.1 Coalesced and uncoalesced access

| | Coalesced | Uncoalesced |
|:--|:--|:--|
| Thread *i* of a warp accesses | address `base + i` | address `base + i × N` (stride N) |
| Memory transactions per warp | few (1 to 4) | up to 32 |
| Bandwidth used | close to peak | a small fraction of peak |

<p align="center"><img src="graphs/01_coalesced_vs_uncoalesced_access.png" width="100%" alt="Coalesced vs uncoalesced access"></p>

### 3.2 Memory types used

| Memory | Where | Speed | Used for |
|:--|:--|:--|:--|
| **Global memory** | GPU DRAM chips (16 GB here) | slow (hundreds of cycles) | the input and output matrices |
| **Shared memory** | inside each SM, shared by one block | fast (a few cycles) | the 32 × 33 tile in the coalesced transpose |
| **Registers** | inside each SM, private to one thread | fastest | loop variables, `sum` in the matmul |

### 3.3 Shared-memory banks and the `+1` padding

Shared memory is split into **32 banks**. If several threads of a warp access **different addresses in the same bank**, the accesses are serialised: a **bank conflict**. A 32 × 32 float tile read **down a column** puts all 32 threads in the same bank. Declaring the tile as `[32][33]` shifts each row by one bank, so a column read touches **32 different banks**.

### 3.4 Formulas (from the manual)

| Quantity | Formula |
|:--|:--|
| Effective bandwidth (transpose) | $\dfrac{2 \times N \times N \times 4 \text{ bytes}}{\text{time}}$ (one read + one write of every float) |
| Floating-point rate (matmul) | $\dfrac{2 \times N^3}{\text{time}}$ (one multiply + one add per *k*) |
| Speedup | $\dfrac{\text{time (uncoalesced)}}{\text{time (coalesced)}}$ |

### 3.5 Launch configuration

| Kernel | Matrix | Block | Grid | Threads |
|:--|:-:|:-:|:-:|--:|
| `transposeNaive`, `transposeCoalesced` | 4096 × 4096 | 32 × 32 = 1,024 threads | 128 × 128 = 16,384 blocks | 16,777,216 (one per element) |
| `matMulNaive` | 1024 × 1024 | 16 × 16 = 256 threads | 64 × 64 = 4,096 blocks | 1,048,576 (one per element of C) |

---

## 4. Experimental Setup

### 4.1 Environment (from screenshots 01–04)

| Item | Value |
|:--|:--|
| GPU | **NVIDIA GeForce RTX 5060 Ti**, 16,311 MiB, compute capability **12.0** |
| NVIDIA driver | **616.92** (WDDM), CUDA version reported by the driver: 13.4 |
| CUDA Toolkit | **13.4** (`V13.4.92`), `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe` |
| Command prompt | **Visual Studio 2026 Developer Command Prompt v18.12.0** (`-arch=x64`) |
| C++ compiler | MSVC **19.52.37029** for x64 (tools 14.52.37025) |
| Compile command | `nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe` |
| Working folder | `C:\Users\PowerX\Documents\Experiment6_CUDA` |
| Date | 28 November 2026 (08:47 – 09:00) |
| CPU model | Not captured |
| Peak memory bandwidth | **448 GB/s** (spec sheet: 128-bit GDDR7 at 28 Gbps; not measured) |
| Peak FP32 compute | **about 23.7 TFLOP/s** (spec sheet: 4,608 CUDA cores × 2 × 2.572 GHz; not measured) |

Full list: [`results/system_info.csv`](results/system_info.csv).

### 4.2 Manual vs actual

| Item | Manual | Actual | Effect |
|:--|:--|:--|:--|
| Platform | Option A (PC with NVIDIA GPU) or Option B (Colab) | **Option A**, Windows lab PC | — |
| Sample GPU in the manual | Tesla T4 (illustrative numbers) | **RTX 5060 Ti** | Different absolute times (expected) |
| Compile command | `nvcc -O2 -o exp6.exe exp6.cu`, add `-arch=sm_XX` if needed | `-arch=sm_120` used from the start | Builds machine code for this GPU directly |
| `CHECK` macro and event names | `cudaError_t e` inside the macro; events named `s`, `e` | renamed to `cudaStatus`, `startEvent`, `stopEvent` | Fixes the compile error of the first build (Section 13) |
| `timeTranspose` | takes a **function pointer** to the kernel | takes a **`bool coalesced`** and launches the right kernel | Same work, same timing |
| `cudaMemset(out, 0, ...)` before each transpose timing | present | **not present** | The second PASS check is not independent (Section 12) |
| Random matrices for the matmul | `rand()` with no seed | `srand(1234)` added | Same data on every run |
| Extra checks | — | matrix size check, `malloc` check, events destroyed | No effect on results |
| Number of runs | at least three | **one** run recorded | Run-to-run variation not known |
| Padding experiment (remove `+1`) | suggested in Section 7 | not done | Bank-conflict cost not measured |

---

## 5. Methodology and Workflow

```mermaid
flowchart LR
    S[PowerShell<br/>nvidia-smi, nvcc --version] --> D[VsDevCmd.bat -arch=x64<br/>where cl, cl, nvidia-smi]
    D --> F[nvcc --list-gpu-arch<br/>Documents\Experiment6_CUDA<br/>notepad exp6.cu]
    F --> B1[nvcc -O2 -arch=sm_120<br/>compile error: cudaEventCreate]
    B1 --> E[edit exp6.cu<br/>rename variables]
    E --> B2[nvcc -O2 -arch=sm_120<br/>build OK]
    B2 --> R[exp6.exe<br/>Part A transpose x2<br/>Part B naive matmul]
    style B1 fill:#FEE2E2
    style B2 fill:#DCFCE7
```

**How each kernel is measured** (the same for all three):

1. Copy the input matrices to the GPU once (`cudaMemcpy`).
2. Launch the kernel **once without timing** (warm-up: removes one-time start-up cost).
3. Record a **CUDA event**, launch the kernel **20 times** (transpose) or **5 times** (matmul), record a second event.
4. **Average time = elapsed time ÷ number of launches.**
5. Copy the result back and **check it on the CPU**: every element for the transpose, 20 random elements (against a `double` reference) for the matmul.
6. Compute bandwidth or GFLOPS with the formulas in Section 3.4.

The four screenshots were renamed in execution order and saved in [`screenshots/`](screenshots); their text was typed into [`results/raw/`](results/raw), and the numbers into [`results/timing_results.csv`](results/timing_results.csv).

---

## 6. Environment Preparation

| Step | Command | Purpose | Result |
|:-:|:--|:--|:--|
| 1 | `nvidia-smi` (PowerShell) | Check the GPU and driver | RTX 5060 Ti, driver 616.92, CUDA 13.4 |
| 2 | `nvcc --version`, `where.exe nvcc` | Check the CUDA Toolkit | release 13.4, V13.4.92 |
| 3 | `where.exe cl` | Find the C++ compiler | **Not found** in plain PowerShell |
| 4 | `Get-ChildItem ... VsDevCmd.bat` | Look for the Visual Studio developer script | Found under `...\Visual Studio\18\Community\Common7\Tools` |
| 5 | `cmd.exe /k '"...\VsDevCmd.bat" -arch=x64'` | Open the Developer Command Prompt (puts `cl.exe` on PATH) | VS 2026 Developer Command Prompt v18.12.0 |
| 6 | `where cl`, `cl` | Check the compiler | `cl.exe` 19.52.37029 for x64 |
| 7 | `nvidia-smi`, `nvcc --version`, `where nvcc` | Re-check inside the developer prompt | Same GPU and toolkit |
| 8 | `nvcc --list-gpu-arch` | List the architectures this `nvcc` supports | `compute_75` … `compute_121`, includes **`compute_120`** |
| 9 | `cd /d "%USERPROFILE%\Documents"`, `mkdir Experiment6_CUDA`, `cd Experiment6_CUDA` | Work in a writable folder | `C:\Users\PowerX\Documents\Experiment6_CUDA` |
| 10 | `notepad exp6.cu` | Create the source file and paste the five parts | File created |

**Why step 3 failed:** `cl.exe` is only on the PATH inside a **Developer Command Prompt**. Steps 4–5 opened one, and step 6 confirmed it.

<p align="center">
  <img src="screenshots/01_powershell_nvidia_smi_nvcc_version.png" width="85%" alt="nvidia-smi and nvcc in PowerShell"><br>
  <em>01 — PowerShell: <code>nvidia-smi</code>, <code>nvcc --version</code>, <code>where.exe nvcc</code>; <code>cl</code> not found yet.</em>
</p>

<p align="center">
  <img src="screenshots/02_dev_prompt_cl_check_and_nvidia_smi.png" width="85%" alt="Developer Command Prompt"><br>
  <em>02 — Developer Command Prompt opened with <code>VsDevCmd.bat -arch=x64</code>; <code>where cl</code>, <code>cl</code>, <code>nvidia-smi</code>.</em>
</p>

<p align="center">
  <img src="screenshots/03_nvcc_arch_list_project_folder_and_compile.png" width="85%" alt="nvcc arch list and first compile"><br>
  <em>03 — <code>nvcc --list-gpu-arch</code>, project folder, and the first compile (its error line is cut off at the bottom).</em>
</p>

---

## 7. The Program (`exp6.cu`)

Full source: [`src/exp6.cu`](src/exp6.cu).

### 7.1 The five parts

| Part | Contents | What it does |
|:-:|:--|:--|
| 1 | Headers, `CHECK` macro, `TILE = 32`, `BLK = 16` | Stops on any CUDA error; sets the block sizes |
| 2 | `transposeNaive`, `transposeCoalesced` | The two transpose kernels |
| 3 | `matMulNaive` | One thread computes one element of C |
| 4 | `timeTranspose`, `checkTranspose`, `checkMatMul` | Timing with CUDA events; checking against the CPU |
| 5 | `main` | Allocates, copies, times each kernel, checks, prints |

### 7.2 Uncoalesced transpose

```cpp
__global__ void transposeNaive(const float *in, float *out, int N)
{
    int x = blockIdx.x * TILE + threadIdx.x;   // column
    int y = blockIdx.y * TILE + threadIdx.y;   // row
    if (x < N && y < N)
        out[x * N + y] = in[y * N + x];        // read: along a row  (coalesced)
                                               // write: down a column (stride N)
}
```

In one warp, `threadIdx.x` runs 0–31, so `x` takes 32 **consecutive** values.
- **Read** `in[y*N + x]`: 32 neighbouring floats, one 128-byte block → **coalesced**.
- **Write** `out[x*N + y]`: consecutive `x` values are **N = 4096 floats (16 KB) apart** → 32 separate places in memory → **uncoalesced**.

### 7.3 Coalesced transpose (shared-memory tile)

```cpp
__global__ void transposeCoalesced(const float *in, float *out, int N)
{
    __shared__ float tile[TILE][TILE + 1];               // +1 padding: no bank conflicts

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < N && y < N)
        tile[threadIdx.y][threadIdx.x] = in[y * N + x];  // coalesced read into the tile

    __syncthreads();                                     // wait until the whole tile is loaded

    x = blockIdx.y * TILE + threadIdx.x;                 // swap the block coordinates
    y = blockIdx.x * TILE + threadIdx.y;
    if (x < N && y < N)
        out[y * N + x] = tile[threadIdx.x][threadIdx.y]; // coalesced write out of the tile
}
```

1. The block reads a 32 × 32 piece of `in` **row by row**: coalesced.
2. `__syncthreads()` makes every thread wait until the whole tile is in shared memory. Without it, a thread could read a tile element that another thread has not written yet.
3. The block **swaps its block coordinates** and writes the tile to the transposed position, again **row by row** in `out`: coalesced.
4. The **transposition itself happens inside shared memory** (`tile[threadIdx.x][threadIdx.y]`), which is fast and on-chip. The `+1` column keeps that column read free of bank conflicts.

### 7.4 Naive matrix multiplication

```cpp
__global__ void matMulNaive(const float *A, const float *B, float *C, int N)
{
    int row = blockIdx.y * BLK + threadIdx.y;
    int col = blockIdx.x * BLK + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++)
            sum += A[row * N + k] * B[k * N + col];   // 2 global reads + 1 multiply-add
        C[row * N + col] = sum;
    }
}
```

Each thread does **N = 1024** loop steps, each with **2 global reads**, so **2,048 reads per thread**. Nothing is shared between threads through shared memory, so the same values of A and B are fetched again and again.

### 7.5 How the results are checked

| Kernel | Check | Tolerance |
|:--|:--|:--|
| Both transposes | **Every** element: `out[j*N + i] == in[i*N + j]` | exact (a copy, no arithmetic) |
| Naive matmul | **20 random elements** against a CPU sum in `double` | relative 10⁻³ + absolute 10⁻³ |

---

## 8. Build and Run

### 8.1 First compile: error

```text
C:\Users\PowerX\Documents\Experiment6_CUDA>nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe
exp6.cu
exp6.cu(73): ... instance of overloaded function "cudaEventCreate" matches the argument list ...
```

Only the first part of the error line is visible (it is cut off at the bottom of screenshot 03). The cause and the fix are explained in [Section 13](#13-troubleshooting-and-issues-encountered).

### 8.2 Second compile and run: success

```text
C:\Users\PowerX\Documents\Experiment6_CUDA>nvcc -O2 -arch=sm_120 exp6.cu -o exp6.exe
exp6.cu

C:\Users\PowerX\Documents\Experiment6_CUDA>exp6.exe
GPU: NVIDIA GeForce RTX 5060 Ti (compute capability 12.0)

=== PART A: MATRIX TRANSPOSE (N = 4096) ===
Uncoalesced :    0.791 ms |   169.6 GB/s | PASS
Coalesced   :    0.418 ms |   320.9 GB/s | PASS
Speedup (uncoalesced / coalesced) = 1.89x

=== PART B: NAIVE MATRIX MULTIPLICATION (N = 1024) ===
Naive matmul:    1.362 ms |  1576.8 GFLOPS | PASS

=== SUMMARY ===
Transpose uncoalesced : 0.791 ms
Transpose coalesced   : 0.418 ms
Naive matmul          : 1.362 ms
```

<p align="center">
  <img src="screenshots/04_exp6_output_transpose_and_matmul.png" width="75%" alt="Program output"><br>
  <em>04 — Second compile succeeds; <code>exp6.exe</code>: both transposes and the naive matmul PASS.</em>
</p>

---

## 9. Consolidated Results

### 9.1 Observation table (manual Section 6)

| Kernel | Matrix size N | Time (ms) | Speedup | Bandwidth / GFLOPS | Result |
|:--|:-:|--:|:-:|--:|:-:|
| Transpose: uncoalesced | 4096 | **0.791** | 1.0× (baseline) | **169.6 GB/s** | **PASS** |
| Transpose: coalesced | 4096 | **0.418** | 0.791 / 0.418 = **1.89×** | **320.9 GB/s** | **PASS** |
| Naive matrix multiplication | 1024 | **1.362** | — | **1576.8 GFLOPS** | **PASS** |

**Speedup of coalesced over uncoalesced transpose = 1.89×**
**GPU model used:** NVIDIA GeForce RTX 5060 Ti · **Compute capability:** 12.0

Data: [`results/timing_results.csv`](results/timing_results.csv).

### 9.2 Numbers checked by hand

| Quantity | Calculation | By hand | Printed |
|:--|:--|--:|--:|
| Bytes moved per transpose | 2 × 4096 × 4096 × 4 | 134,217,728 B (134.2 MB) | — |
| Uncoalesced bandwidth | 134.2 MB ÷ 0.791 ms | 169.7 GB/s | 169.6 GB/s |
| Coalesced bandwidth | 134.2 MB ÷ 0.418 ms | 321.1 GB/s | 320.9 GB/s |
| Speedup | 0.791 ÷ 0.418 | 1.892× | 1.89× |
| Matmul operations | 2 × 1024³ | 2,147,483,648 FLOP | — |
| Matmul rate | 2.147 GFLOP ÷ 1.362 ms | 1576.7 GFLOPS | 1576.8 GFLOPS |

The last digits differ slightly because the printed times are rounded to 3 decimals, while the program divides the unrounded times.

### 9.3 Share of the GPU's peak (spec-sheet values)

| Kernel | Achieved | Peak | Share |
|:--|--:|--:|--:|
| Transpose uncoalesced | 169.6 GB/s | 448 GB/s | **38 %** |
| Transpose coalesced | 320.9 GB/s | 448 GB/s | **72 %** |
| Naive matmul | 1576.8 GFLOPS | about 23,700 GFLOPS | **6.7 %** |

All derived values: [`results/summary_metrics.csv`](results/summary_metrics.csv) (written by the graph script).

---

## 10. Performance Analysis

All graphs are made with **matplotlib** by [`scripts/generate_graphs.py`](scripts/generate_graphs.py) from [`results/timing_results.csv`](results/timing_results.csv).

### 10.1 Fig. 2 — Transpose execution time

<p align="center"><img src="graphs/02_transpose_execution_time.png" width="70%" alt="Transpose time"></p>

**What the graph shows:** both kernels move exactly the same 134.2 MB. The coalesced kernel does it in **0.418 ms**, the uncoalesced one in **0.791 ms**. The only difference between them is the **order in which memory is written**, and that alone makes the coalesced version **1.89× faster**.

### 10.2 Fig. 3 — Effective bandwidth

<p align="center"><img src="graphs/03_transpose_effective_bandwidth.png" width="72%" alt="Bandwidth"></p>

**What the graph shows:** the coalesced kernel uses **320.9 GB/s (72 %)** of the 448 GB/s the memory can deliver. The uncoalesced kernel uses only **169.6 GB/s (38 %)**: its strided writes need many separate memory transactions, and each one carries mostly bytes that are not needed.

### 10.3 Fig. 4 — Naive matrix multiplication vs the GPU's peak

<p align="center"><img src="graphs/04_naive_matmul_vs_peak.png" width="85%" alt="Naive matmul vs peak"></p>

**What the graph shows:** the naive matmul reaches **1,576.8 GFLOPS**, only **6.7 %** of what the GPU's cores could compute. Each multiply-add needs **two global loads**, so the cores spend most of their time waiting for data instead of computing.

### 10.4 Fig. 5 — Measured vs the manual's sample

<p align="center"><img src="graphs/05_measured_vs_manual_sample.png" width="85%" alt="Measured vs manual sample"></p>

**What the graph shows:** the manual's numbers are **illustrative values for a Tesla T4**, not a reference run. The pattern the manual asks for is the same here: **both transposes PASS**, the **coalesced one is clearly faster**, and the naive matmul is **far below peak**. The RTX 5060 Ti is a newer GPU, so all its times are lower. Its speedup (1.89×) is smaller than the sample's (2.57×) because its uncoalesced kernel already reaches a higher bandwidth (169.6 vs 145.1 GB/s).

---

## 11. Comparison

| | Uncoalesced transpose | Coalesced transpose |
|:--|:--|:--|
| Global read | along a row: **coalesced** | along a row: **coalesced** |
| Global write | down a column, stride 4096: **uncoalesced** | along a row: **coalesced** |
| Shared memory | none | 32 × 33 tile (4.2 KB) per block |
| Synchronisation | none | one `__syncthreads()` per block |
| Time | 0.791 ms | **0.418 ms** |
| Bandwidth | 169.6 GB/s (38 % of peak) | **320.9 GB/s (72 % of peak)** |
| Result | PASS | PASS |

**Why the extra steps still win:** the coalesced kernel does **more work** (an extra copy into shared memory and a barrier), but shared memory is **on-chip and fast**. Making the slow global-memory writes coalesced saves far more time than the extra steps cost.

---

## 12. Observations and Limitations

**Observations:**

1. Both transposes produced the **correct result** (PASS), and so did the naive matmul.
2. The coalesced transpose was **1.89× faster** than the uncoalesced one, with the same amount of data moved.
3. The coalesced transpose reached **72 %** of peak bandwidth; the uncoalesced one **38 %**.
4. The naive matmul reached **1,576.8 GFLOPS, 6.7 %** of the FP32 peak.
5. The naive matmul's loads request **8.59 GB** in total (2 × 1024³ × 4 bytes). In 1.362 ms that would need **6,307 GB/s** if every load went to DRAM, about **14× more** than the GPU's 448 GB/s. So most of these loads must be served by the **on-chip caches** (L1 and L2), not by DRAM. Even so, the kernel stays far below peak, because it does only one multiply-add per two loads and never reuses data on purpose through shared memory.
6. The uncoalesced transpose (38 % of peak) was not as slow as "up to 32 transactions per warp" might suggest. A likely reason is that writes from neighbouring warps fall into the same memory segments and are partly combined in the L2 cache before they reach DRAM. This was **not measured** (no profiler was used).

**Limitations:**

| Limitation | Effect |
|:--|:--|
| **Only one run** recorded (manual asks for at least three) | Run-to-run variation is not known |
| No `cudaMemset(out, 0, ...)` before each transpose timing | The coalesced kernel writes into the same buffer the uncoalesced kernel already filled correctly, so its PASS check would also pass if it wrote nothing. The kernel code is the manual's and writes every element, but the check does not prove it independently |
| Padding experiment (remove `+1`) not done | The bank-conflict cost was not measured |
| No profiler (Nsight Compute) | Transactions per request and cache hit rates are explained, not measured |
| Peak bandwidth and peak FP32 are spec-sheet values | Percentages of peak are calculated, not measured |
| CPU model not captured | Not needed for GPU-only timings |
| Error line of the first compile is cut off in screenshot 03 | Its full text is not available |

---

## 13. Troubleshooting and Issues Encountered

### 13.1 Things seen during this experiment

| What was seen | Screenshot | Explanation and fix |
|:--|:-:|:--|
| `where.exe cl` → `INFO: Could not find files for the given pattern(s).` | 01 | Plain PowerShell does not have `cl.exe` on the PATH. **Fixed** by opening the Developer Command Prompt with `VsDevCmd.bat -arch=x64` (screenshot 02) |
| First compile: `exp6.cu(73): ... instance of overloaded function "cudaEventCreate" matches the argument list` | 03 | See below. **Fixed** by renaming the variables; the second compile succeeded (screenshot 04) |

**Why the manual's code gives this compile error.** The manual's `CHECK` macro declares a variable named **`e`**:

```cpp
#define CHECK(call) do { cudaError_t e = (call); ... } while (0)
```

and its timing functions also name a CUDA event **`e`**:

```cpp
cudaEvent_t s, e;
CHECK(cudaEventCreate(&e));
```

After the macro expands, the line becomes `cudaError_t e = (cudaEventCreate(&e));`. Inside that line, **`e` now means the new `cudaError_t e`**, not the event. So `cudaEventCreate` receives a pointer to a `cudaError_t` instead of a pointer to a `cudaEvent_t`, and no version of `cudaEventCreate` accepts that: the compiler reports that no instance of the overloaded function matches the argument list.

**The fix in [`src/exp6.cu`](src/exp6.cu):** the macro's variable is named `cudaStatus`, and the events are named `startEvent`/`stopEvent` and `matrixStartEvent`/`matrixStopEvent`, so the names can no longer clash. (Only the first part of the error line is readable in screenshot 03; this explanation matches the visible text and the changes made in the final source.)

### 13.2 General troubleshooting guide (from the manual)

| Problem | Likely cause / fix |
|:--|:--|
| `nvcc: command not found` | CUDA Toolkit not installed or not on PATH. On Windows use the x64 Developer prompt; on Colab use a GPU runtime |
| `no CUDA-capable device is detected` | No NVIDIA GPU, or the driver is missing. Check `nvidia-smi`; on Colab enable the GPU runtime |
| Result shows FAIL | Check the index expressions, especially the swapped block indices in the coalesced kernel and the bounds checks |
| Very small speedup | Matrix too small. Use N = 4096 or larger for the transpose so that memory traffic dominates |
| Out of memory | Reduce N, for example `exp6.exe 2048 512` |
| `the provided PTX was compiled with an unsupported toolchain` | Add `-arch=sm_XX` for your GPU (`sm_120` for RTX 50-series) or update the driver |

---

## 14. Important Terms

| Term | Meaning |
|:--|:--|
| **Warp** | 32 threads that execute the same instruction together |
| **Global memory** | The GPU's main memory (DRAM); large but slow |
| **Memory transaction** | One wide read or write between the SM and global memory |
| **Coalesced access** | The threads of a warp use neighbouring addresses → few transactions |
| **Uncoalesced (strided) access** | The threads of a warp use addresses far apart → many transactions |
| **Stride** | The distance between the addresses of neighbouring threads (here N = 4096 floats) |
| **Row-major storage** | A matrix stored row after row; element (r, c) is at index `r * N + c` |
| **Shared memory** | Small, fast, on-chip memory shared by the threads of one block |
| **Tile** | A small square piece of the matrix (here 32 × 32) handled by one block |
| **`__syncthreads()`** | A barrier: every thread of the block waits until all have reached it |
| **Bank / bank conflict** | Shared memory has 32 banks; two threads of a warp hitting different addresses in one bank are served one after the other |
| **Padding (`TILE + 1`)** | One extra column that moves each row of the tile to a different bank |
| **`dim3`** | A CUDA type for 2D/3D block and grid sizes, e.g. `dim3 block(32, 32)` |
| **Effective bandwidth** | Useful bytes moved ÷ time (GB/s) |
| **GFLOPS** | Billions of floating-point operations per second |
| **Memory-bound** | Limited by how fast data can be moved, not by arithmetic |
| **CUDA events** | GPU-side time stamps used to time kernels |
| **Warm-up launch** | One untimed launch first, so start-up cost is not measured |

---

## 15. Viva Questions and Answers

| # | Question (manual Section 9) | Answer |
|:-:|:--|:--|
| 1 | What is a warp, and what does it mean for a memory access to be coalesced? | A warp is 32 threads executing together. An access is coalesced when the 32 threads use neighbouring addresses, so the hardware serves them with a few wide transactions |
| 2 | Which access in the uncoalesced transpose is strided: the read or the write? Why? | The **write** `out[x*N + y]`. Neighbouring threads have consecutive `x`, so their output addresses are N floats apart. The read `in[y*N + x]` is consecutive |
| 3 | Why is `__syncthreads()` required in the coalesced transpose? | A thread writes out an element that **another thread** loaded into the tile. The barrier makes sure the whole tile is loaded before anyone reads it |
| 4 | What is a shared-memory bank conflict, and what does the `+1` padding do? | Several threads of a warp access different addresses in the same bank, so the accesses are serialised. The padding shifts each row by one bank, so reading a column touches 32 different banks |
| 5 | Why use CUDA events instead of a CPU timer around the kernel launch? | A kernel launch returns to the CPU immediately. Events are recorded on the GPU, so they measure the kernel's actual run time |
| 6 | How many global-memory reads does one thread perform in the naive matmul for N = 1024? | 2 per step × 1024 steps = **2,048 reads** |
| 7 | How would shared-memory tiling reduce the global traffic of matrix multiplication? | A block loads a tile of A and a tile of B into shared memory **once**, and every thread of the block reuses them. With 16 × 16 tiles, each value is read from global memory about **16× fewer** times |

---

## 16. Conclusion

A coalesced and an uncoalesced **matrix transpose** (N = 4096) and a **naive matrix multiplication** (N = 1024) were implemented, timed with CUDA events and checked on the CPU, on an **NVIDIA GeForce RTX 5060 Ti**.

- **Correctness:** all three kernels **PASSED**.
- **Coalescing:** the uncoalesced transpose took **0.791 ms (169.6 GB/s)** and the coalesced transpose **0.418 ms (320.9 GB/s)**, a **1.89× speedup** for moving exactly the same data. The coalesced kernel used **72 %** of the GPU's peak bandwidth, the uncoalesced one **38 %**.
- **Naive matmul:** **1.362 ms, 1,576.8 GFLOPS**, only **6.7 %** of the FP32 peak, because every multiply-add needs two global loads and nothing is reused through shared memory.
- **Build lesson:** the manual's code uses the name `e` both inside the `CHECK` macro and for a CUDA event; renaming the variables fixed the compile error.

**Key lesson:** the same amount of data movement can run at very different speeds depending on the **access pattern**. Shared memory can absorb the awkward part of an access (here the transposition) so that global memory is always read and written in neighbouring blocks.

---

## 17. Repository Structure and Reproduction

```text
Experiment_6/
├── README.md                                              ← this report
├── screenshots/
│   ├── 01_powershell_nvidia_smi_nvcc_version.png
│   ├── 02_dev_prompt_cl_check_and_nvidia_smi.png
│   ├── 03_nvcc_arch_list_project_folder_and_compile.png
│   └── 04_exp6_output_transpose_and_matmul.png
├── src/
│   └── exp6.cu                                            ← the program that was run
├── results/
│   ├── raw/                                               ← text of screenshots 01-04
│   ├── system_info.csv                                    ← GPU, driver, toolkit, compiler
│   ├── timing_results.csv                                 ← measured run + manual sample
│   └── summary_metrics.csv                                ← hand-checked values (written by the script)
├── scripts/
│   ├── build_and_run.bat                                  ← compile with -arch=sm_120 and run 3 times
│   └── generate_graphs.py                                 ← matplotlib graph generator
└── graphs/                                                ← 5 generated figures
```

**Reproduce (Windows, Developer Command Prompt for VS, from the `Experiment_6` folder):**

```bat
nvidia-smi
nvcc --version
where cl

nvcc -O2 -arch=sm_120 src\exp6.cu -o exp6.exe
exp6.exe

:: or build and run three times
scripts\build_and_run.bat

:: Regenerate the graphs
pip install matplotlib pandas
python scripts\generate_graphs.py
```

Change `sm_120` to match your GPU (for example `sm_89` for RTX 40-series, `sm_75` for a Tesla T4).

---

## 18. References

1. NVIDIA, *CUDA C++ Programming Guide* (thread hierarchy, shared memory, `__syncthreads()`, events).
2. NVIDIA, *CUDA C++ Best Practices Guide* (coalesced access to global memory, shared-memory bank conflicts, effective bandwidth).
3. M. Harris, *An Efficient Matrix Transpose in CUDA C/C++*, NVIDIA Technical Blog.
4. D. B. Kirk and W. W. Hwu, *Programming Massively Parallel Processors*, 4th ed., Morgan Kaufmann, 2022 (memory coalescing, tiled matrix multiplication).
5. NVIDIA, *GeForce RTX 5060 Ti* product specifications (memory bandwidth, CUDA cores, boost clock).
6. *Experiment 6: Memory Optimization in CUDA*, Memory Systems and Synchronization Laboratory Manual.

---

<div align="center"><sub>Experiment 6 · Parallel Computing and GPU Programming Laboratory</sub></div>
