# Dual-GPU lab run (E6–E8): results and observations

Date of run: 2026-12-13 (lab PC, `run_log.txt`). Every number below is computed by `../analyse_results.py`
(E6–E8) or `../../simulator/validate_dual.py` (simulator check) from the CSV files in this folder.

## Setup
- 2 × NVIDIA RTX 4500 Ada Generation, 24 GB each; driver 582.16; PyTorch 2.11.0+cu128; Windows (WDDM) (`run_log.txt`, `env_nvidia_smi.txt`).
- 2-GPU jobs ran with PyTorch DataParallel (the check passed; the manual fallback was not needed).
- GPU interconnect topology: **Not captured** (`nvidia-smi topo -m` failed: "Option -m is missing its value").
- Full run: 14 parts, 39.3 min, no failed job. `job_logs/*.err` hold warnings only (NumPy missing, no NCCL in the Windows build, cuBLAS context).

## Terms
- `ngpu` = number of GPUs a job asks for (1 or 2). A 2-GPU job is a *gang* job: it starts only when both GPUs are free and holds both until it ends.
- JCT = job completion time = end − submit. Wait = start − submit.

## E6 — same job on GPU 0 vs GPU 1 (`profile_gpu.csv`)
| Model | Batch | GPU 0 ms/iter | GPU 1 ms/iter | GPU 1 vs GPU 0 |
|---|---|---|---|---|
| mlp | 32 | 1.363 | 1.414 | +3.8 % |
| mlp | 128 | 1.577 | 1.627 | +3.2 % |
| cnn | 32 | 7.303 | 7.401 | +1.3 % |
| cnn | 128 | 32.386 | 32.349 | −0.1 % |
| lstm | 32 | 5.059 | 5.967 | +17.9 % |
| lstm | 128 | 7.216 | 8.446 | +17.0 % |
| transformer | 32 | 8.678 | 9.223 | +6.3 % |
| transformer | 128 | 40.605 | 41.230 | +1.5 % |

- Mean |difference| 6.4 %. LSTM is ~17–18 % slower on GPU 1. The cause is **not captured** (topology unknown).
- Start-up inside a job (`wall_s − iters × ms`): mean 2.196 s (2.028–2.554 s).

## E7 — 1 GPU vs 2 GPUs (DataParallel) (`scaling.csv`)
| Model | Batch | 1 GPU ms/iter | 2 GPUs ms/iter | Speed-up |
|---|---|---|---|---|
| cnn | 128 | 32.447 | 17.387 | 1.87× |
| transformer | 128 | 40.713 | 25.006 | 1.63× |
| cnn | 32 | 7.344 | 5.992 | 1.23× |
| transformer | 32 | 8.723 | 12.752 | 0.68× |
| lstm | 128 | 7.348 | 17.606 | 0.42× |
| lstm | 32 | 4.978 | 17.572 | 0.28× |
| mlp | 128 | 1.578 | 29.739 | 0.05× |
| mlp | 32 | 1.361 | 29.767 | 0.05× |

- Only large-compute jobs gain from a second GPU. For small jobs, DataParallel's per-step copy of the model and
  data to both GPUs costs more than it saves (LSTM and MLP take 17.6–29.8 ms/iter on 2 GPUs vs 1.4–7.3 ms/iter on one).
- Consequence: giving a job 2 GPUs can make it slower (MLP 20×). Asking for more GPUs is not always better.

## E8 — live scheduler, 30 jobs, 3 seeds (`sched_<policy>_seed<N>.csv`)
Mean over seeds 1–3:

| Policy | Avg JCT (s) | Avg wait (s) | Wait 1-GPU (s) | Wait 2-GPU (s) | Worst wait (s) | Makespan (s) |
|---|---|---|---|---|---|---|
| FIFO | 37.40 | 30.52 | 27.95 | 34.61 | 68.26 | 169.38 |
| SJF (exact estimates) | 25.48 | 18.56 | 11.30 | 31.31 | 112.67 | 169.47 |
| EASY backfill (exact estimates) | 33.40 | 26.50 | 22.97 | 32.55 | 61.46 | 160.64 |
| PBF, ours (predictions only) | 26.17 | 19.21 | 6.43 | 40.90 | 98.02 | 166.19 |

Per seed avg JCT (s): FIFO 42.23 / 26.12 / 43.86; SJF 26.98 / 23.30 / 26.15; backfill 38.28 / 25.96 / 35.96; PBF 33.00 / 22.96 / 22.57.

Observations:
1. Gang rule held: every 2-GPU job ran on "0+1" at the same time in all 12 runs.
2. PBF cut avg JCT by 30 % vs FIFO (37.40 → 26.17 s) and was within 0.7 s of SJF.
   PBF beat SJF on seeds 2 and 3 and lost on seed 1. With 3 seeds this difference is **not significant**.
3. The comparison favours SJF: SJF and backfill used runtimes built from E6/E7 measurements
   (mean error vs real runtime ~10 %), PBF used only the users' past jobs (mean error ~35 %; 25–26 of 30 within 2×).
4. Backfill had the shortest makespan (160.64 s) and the lowest worst-case wait (61.46 s).
5. PBF's cost: 2-GPU jobs waited longer (40.90 s vs 31–35 s), and the worst reserved job per seed started
   49.37 / 69.18 / 103.25 s after its first reservation (backfill: ≤ 1.22 s). Two causes, seen in the per-job rows:
   - By design (R19): later jobs with a smaller predicted GPU time move ahead of a waiting 2-GPU job, so it stops being
     the head and its reservation no longer protects it (seed 3: J03, reserved at 11.48 s, started 114.74 s after
     about 25 jobs ran first).
   - Wrong predictions: e.g. seed 2 J10 predicted 7.41 s, ran 19.3 s; seed 1 J05 predicted 7.77 s, ran 21.3 s.
   This is a starvation / fairness problem for gang jobs. It must be reported, and fixed in the next version
   (e.g. ageing of priority, or keeping a reservation once given).
6. Real runtimes were on average 0.5 s longer than the estimates, because `wall_s` (inside `job.py`) does not include
   Python process launch and exit. Under backfill this caused small reservation overruns (≤ 1.22 s).
7. Seed-to-seed spread is large (FIFO avg JCT 26–44 s). All conclusions rest on 3 seeds × 30 jobs.

## Simulator check against the lab (V3/V4, `../../simulator/validation_dual.csv`)
Simulator inputs come from E6/E7 only: durations from ms/iter, start-up 2.574 s = 2.196 s inside the job + 0.378 s
median gap between consecutive E6 jobs (process exit + launch). E8 outcomes were not used as inputs.
- Mean |avg JCT error| 6.4 %, mean |makespan error| 2.4 % over 12 runs (largest: SJF seed 1, +17.7 %).
- Policy ranking by avg JCT: pairwise agreement 18/18, of which one pair is a tie in the simulator
  (seed 2: FIFO = backfill = 24.28 s; lab 26.12 vs 25.96 s).
- Head-delayed jobs under PBF: lab 17 / 17 / 16, simulator 19 / 19 / 15. Under backfill: lab 20 / 24 / 16, simulator 0,
  because in the simulator the estimate equals the true runtime (the 0.5 s launch gap of observation 6 does not exist there).
- Earlier check on the single-GPU lab (E4): 13.5 % mean JCT error (`../../simulator/validation_E4.csv`).

## Figures
`figures/gantt_seed1.png` … `gantt_seed3.png`: measured timeline of each job on GPU 0 / GPU 1 per policy
(blue = 1-GPU job, orange = 2-GPU gang job). Made by `../plot_gantt.py`.

## Same policy on a production trace (E10, Helios Venus, September 2020)
Details: `../../simulator/RESULTS_v3.md`. Avg JCT (s): FIFO 73,652; SJF 21,514; backfill 20,714; PBF 36,724;
PBF rule with perfect predictions 14,369; P12's QSSF 18,349 (P12's own simulator).
The lab finding (PBF ≈ SJF) does not carry over to 25,416 Helios jobs with the simple predictor. The rule is strong
(perfect predictions: best of all), but prediction errors starve multi-GPU jobs (avg queue 53,071 s).
