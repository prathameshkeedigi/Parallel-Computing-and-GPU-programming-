# Project 23: GPU Cluster Scheduling Simulator for AI Workloads

**This file is the single source of truth for the project.** If another file disagrees with this one, check the
source file named here (the CSV or log), fix the wrong file, and record the fix in section 9.
Last updated: **2026-12-16**.

---

## 0. Rules for every person and every AI agent working on this project (read first)

1. **Never invent data.** Every number must come from a file in this repository (named next to it). If a result has
   no evidence, write **"Not captured"**.
2. **No silent decisions or assumptions.** If you make any choice (a parameter, a threshold, a file to skip, a test to
   drop), write it down: in your message *and* in section 7 of this file, marked as "our choice".
3. **Decisions that change the project belong to the team lead**, not to an agent: the project conclusion, the
   experiment plan, the scope, what is published. Ask; do not decide.
4. **Requirements first, then tests, then code** (test-driven). Every rule has an ID (R1, R2, ...) in a
   `REQUIREMENTS*.md` file. New code needs a new rule and a test that fails before the code exists.
5. **Never overwrite results.** Raw result files (`*.csv`, `*_run_log.txt`) are evidence. New runs write new files.
6. **Rules and decision rules are fixed before a run**, never changed after seeing the results.
7. Report weaknesses next to results. A negative result is reported as it is.
8. Name exact file paths when you refer to a file.

---

## 1. What the project is (in five lines)

- A GPU cluster runs many AI training jobs. A **scheduler** decides which waiting job gets GPUs next.
- We built a **discrete-event simulator** of a GPU cluster (`simulator/gpusim/`), checked it against **real GPUs**
  (single-GPU and dual-GPU lab runs), and replayed a **real production trace** (Helios, SenseTime, 2020).
- We designed our own policy, **PBF** (Prediction-driven gang-aware BackFill), and compared it with FIFO, SJF,
  EASY backfill, QSSF (from paper P12) and a Kueue-style BestEffortFIFO (industry default).
- **Main finding so far (Helios, fair test, 4 months):** Kueue-style BestEffortFIFO, which uses no runtime
  prediction, beat PBF in all 4 test months. On this cluster, prediction did not add value over BestEffortFIFO.
- **Fair lab rerun (dual GPU, 10 seeds, 2026-12-16):** the opposite: PBF had lower avg JCT than BestEffortFIFO on
  10 of 10 seeds; PBF vs QSSF no significant difference (section 6.4). Lab predictions were far more accurate than
  on Helios. The project conclusion is still open (team lead, section 8).

---

## 2. Current status (2026-12-16)

| Part | Status | Evidence |
|---|---|---|
| Literature survey (20 papers) | Done | `literature_survey/Literature_Survey_Report.md` |
| Single-GPU lab (E1–E4) | Done | `results/`, `simulator/validation_E4.csv` |
| Simulator (TDD) | Done, 83 tests + 69 blind tests pass | `simulator/REQUIREMENTS.md`, `simulator/tests*/` |
| Dual-GPU lab (E6–E8) | Done (first run, 2026-12-13) | `lab_dual/results_dual/OBSERVATIONS.md` |
| Helios experiments (E5, E10–E14) | Done | `simulator/RESULTS_v3.md` |
| Fair lab rerun (Option A) | Done, 2026-12-16 (30/30 runs) | `results_fair_seeds1-10/`, `lab_dual/results_fair/fair_summary.csv`, `fair_pairs.csv` |
| Project conclusion | **Not decided** (team lead) | — |
| Final write-up / report | **Not started** | — |

Tests (run 2026-12-16): `simulator/tests` 83 passed, `simulator/tests_blind` 69 passed,
`lab_dual/tests` 52 passed, `lab_dual/tests_blind` 63 passed.

---

## 3. Navigation: what to read, in this order

1. **This README** (sections 1–9).
2. `literature_survey/Literature_Survey_Report.md`: why the problem matters, what 20 papers did, the gaps.
3. `simulator/REQUIREMENTS.md`: every simulator rule (R1–R31) and every Helios experiment (E5, E10–E14), written
   before the code.
4. `simulator/RESULTS_v3.md`: all Helios results, with limits.
5. `lab_dual/REQUIREMENTS_POLICY.md`: our policy PBF (R18–R21) and the fair rerun (R22–R27).
6. `lab_dual/results_dual/OBSERVATIONS.md`: the dual-GPU lab results (first run). The fair rerun results are in
   section 6.4 of this README (no separate observations file yet).
7. `presentation/PGC_Project23_Progress_Review.pptx`: 7-slide progress deck. Known gap: slide 4 does not say
   that SJF and backfill used exact runtimes there.

### Folder map

| Path | What it holds |
|---|---|
| `PGC_Project23_Literature_Survey_Methodology (1).md` | The team's survey method document |
| `literature_survey/` | Survey: `README.md` (folder guide), report, `papers_master.csv` (20 papers), search / screening / verification logs, `notes/` (one note per paper), `references.bib`, `scripts/` (pipeline). PDFs and full-text Markdown are **not** in the repo (copyright) |
| `lab_measurements/` | Single-GPU lab code (E1 profiling, E2 interference, E3 mini scheduler) and its first result copy in `results/` |
| `results/` | Single-GPU lab results used by the simulator: `profile.csv` (E1), `interference.csv` (E2), `sched_*_s{1,2}.csv` (E3), `trace_seed{1,2,3}.csv` + `sched_*_seed*.csv` (E4, 40 jobs), `env_nvidia_smi.txt` |
| `lab_measurements.zip`, `lab_measurements_40jobs.zip` | Packages taken to the lab for the single-GPU runs |
| `simulator/gpusim/` | The simulator: `__init__.py` (`simulate`, R18 `Predictor`), `gbdt.py` (`QSSFPredictor`, R27), `traces.py` (Helios loader, R14–R17) |
| `simulator/validate_lab.py`, `validate_dual.py`, `validate_p12.py` | Simulator vs single-GPU lab, vs dual-GPU lab, vs P12 Table 3 |
| `simulator/run_e5.py`, `run_e10.py` … `run_e14.py`, `fair_baselines.py`, `rca_pbf.py`, `diag_e10_oracle.py`, `e14_stats.py` | Helios experiment scripts; each writes the CSV / log of the same name |
| `simulator/tests/`, `simulator/tests_blind/` | Developer tests; blind tests written by an independent agent from the requirements only (`AMBIGUITIES*.md` = its questions) |
| `lab_dual/` | Dual-GPU lab: `job.py` (one real PyTorch job), `dual_scheduler.py` (live scheduler), `policy.py` (all policies), `predictor.py` (R18/R22), `trace_gen.py` (job lists, R25), `fair.py` (rerun plan, R26), `run_dual.py` (one command), `analyse_fair.py` (rerun analysis, R27), `LAB_STEPS.md` (first run), `LAB_STEPS_FAIR.md` (rerun) |
| `lab_dual/results_dual/` | First dual-GPU run: `profile_gpu.csv` (E6), `scaling.csv` (E7), `trace_seed*.csv`, `history_seed*.csv`, `sched_<policy>_seed*.csv` (E8), `run_log.txt`, `figures/gantt_seed*.png`, `OBSERVATIONS.md` |
| `lab_dual.zip` | Package used for the first dual-GPU run |
| `lab_fair.zip` | Package for the fair rerun (Option A); verified from a fresh unzip on 2026-12-16 |
| `results_fair_seeds1-10/` | Raw fair-rerun results from the lab: `sched_befifo_seed*.csv`, `sched_qssf_r18_seed*.csv`, `sched_pbf_r18_seed*.csv` (30 files, 30 jobs each), `trace_seed1-10.csv`, `history_seed1-10.csv`, `run_log.txt`, `env_nvidia_smi.txt`. Placed at the project root, not in `lab_dual/` as `LAB_STEPS_FAIR.md` says (D19) |
| `lab_dual/results_fair/` | Fair-rerun analysis written by `analyse_fair.py`: `fair_summary.csv` (per seed and policy), `fair_pairs.csv` (per pair) |
| `presentation/` | Progress deck and its generator `build_deck.js` |
| `traces/` | **Not in the repo** (362 MB, files over GitHub's 100 MB limit). See section 10 |

---

## 4. Terms used everywhere

- **Job**: one training run; asks for 1 or more GPUs and runs for some time.
- **Gang rule**: a job starts only when **all** its GPUs are free at once.
- **JCT** (job completion time) = finish time − submit time. **Avg JCT** is the main metric. **Wait** = start − submit.
  **Makespan** = time until the last job finishes.
- **FIFO**: arrival order; a blocked first job blocks everyone behind it.
- **SJF**: shortest (runtime estimate) first.
- **EASY backfill**: FIFO, but the blocked first job gets a reservation (*shadow time*); later jobs may jump ahead only
  if they end before that time.
- **PBF (ours)**: predict each job's runtime from history, order by predicted GPU-time (GPUs × predicted runtime),
  then backfill using the predictions (R18–R21).
- **QSSF** (paper P12): the same GPU-time order as PBF, **without** backfill.
- **BestEffortFIFO (Kueue-style)**: arrival order; if the first job does not fit, every later job that fits starts.
  No runtime, no reservation. We model the queue order only (no quotas, cohorts or preemption), so reports must call
  it "Kueue-style", not Kueue (R30).
- **qssf_be**: predicted GPU-time order plus BestEffort fill (R31).
- **R18 predictor**: median runtime of the user's last 5 finished jobs with the same GPU count; fallbacks: all jobs
  with that GPU count, then all jobs, then a default. **GBDT predictor** (R27): gradient-boosted trees on job
  features, mixed with R18 by weight λ, quantile q.
- **Exact / upper bound**: a policy given the true runtime. Not achievable in practice; used only as a reference.
- **Helios**: SenseTime's GPU datacenter; public trace of 3.36 million jobs, April–September 2020, 4 clusters
  (Venus, Earth, Saturn, Uranus; 6,416 GPUs) from paper P12 (SC'21). Each cluster is split into **VCs** (virtual
  clusters, one per team, each with a GPU quota); jobs queue only inside their VC. Helios itself used Slurm with FIFO.
- **Seed**: the starting number of the random generator; the same seed always gives the same job list.

---

## 5. How the project evolved (timeline)

| Date (2026) | Step | Main output |
|---|---|---|
| 12-10 | Literature survey: OpenAlex + arXiv, 1,689 records → 20 papers (14 core, 5 foundational, 1 survey) | `literature_survey/` |
| 12-10 | Single-GPU lab (RTX 5060 Ti): E1 profiling, E2 interference, E3 12-job scheduler | `results/` |
| 12-10 → 12-13 | Simulator built test-first; calibrated on E3 only; validated on held-out E4 (40 jobs, 3 seeds); E5 scale runs on Helios | `simulator/`, `validation_E4.csv`, `results_e5.csv` |
| 12-13 | Reproduced P12 Table 3 (Venus, September). Designed PBF. Built the dual-GPU lab package | `validate_p12.py`, `lab_dual/` |
| 12-13 | Dual-GPU lab run (2 × RTX 4500 Ada): E6, E7, E8 | `lab_dual/results_dual/` |
| 12-13 | PBF on Helios (E10), fair baselines, root-cause analysis, history leak found and fixed, GBDT predictor (E11) | `results_e10.csv`, `fair_baselines.csv`, `rca_pbf.csv`, `e11_*.csv` |
| 12-14 | Status review; fair lab rerun prepared, then paused | — |
| 12-16 | Independent review (Antigravity, S2): findings F1–F4. E12: online baselines, QSSF, held-out tuning | `e12_*.csv` |
| 12-16 | Kueue-style BestEffortFIFO added; E13 (September) and E14 (June–September): BestEffortFIFO beats PBF | `e13_*`, `e14_*` |
| 12-16 | Fair lab rerun redesigned (QSSF + BestEffortFIFO in the lab, trace safety F4 fixed, analysis rule fixed); plan reduced to Option A (one machine, 60–90 min) | `lab_fair.zip` |
| 12-16 | Fair lab rerun run on the dual-GPU PC (30 runs, 92.1 min) and analysed: PBF beats BestEffortFIFO on avg JCT 10/10 seeds; PBF vs QSSF no significant difference | `results_fair_seeds1-10/`, `lab_dual/results_fair/` |

---

## 6. Results (every number with its source)

### 6.1 Single-GPU lab: NVIDIA RTX 5060 Ti (`results/`)
- **E1** profiling: MLP, CNN, LSTM, Transformer × batch 32/128, 200 iterations, 3 repetitions (`results/profile.csv`).
- **E2** interference: 1–4 jobs sharing one GPU ran 2.39×–4.91× slower (`results/interference.csv`).
- **E3**: 12-job trace, used **only** to calibrate the simulator's start-up time.
- **E4** validation (held out): 40 jobs, seeds 1–3, FIFO/SJF, 1 and 2 slots. Simulator error: avg JCT 13.5 %,
  makespan 3.9 % (mean over 12 runs). Worst: −43.5 % (seed 2, SJF, 2 slots). The simulator was too fast in 11 of 12
  runs (`simulator/validation_E4.csv`; review PGC-S2-F3).

### 6.2 Dual-GPU lab, first run, 2026-12-13 (`lab_dual/results_dual/`)
Hardware: 2 × RTX 4500 Ada 24 GB, driver 582.16, PyTorch 2.11.0+cu128, Windows. 39.3 min, no failed job.
GPU interconnect topology: Not captured.
- **E6** GPU0 vs GPU1: mean difference 6.4 %; LSTM 17–18 % slower on GPU1 (cause not captured).
- **E7** one job on 2 GPUs (DataParallel): CNN b128 1.87×, Transformer b128 1.63×, CNN b32 1.23×; small jobs get
  slower (Transformer b32 0.68×, LSTM 0.42×/0.28×, MLP 0.05×).
- **E8** live scheduler: 30 jobs per seed, seeds 1–3, 4 policies = 12 runs = 360 real job executions.

| Policy (mean of 3 seeds) | Avg JCT | Wait of 2-GPU jobs |
|---|---|---|
| FIFO | 37.40 s | 34.61 s |
| SJF (profiled runtime) | 25.48 s | 31.31 s |
| Backfill (profiled runtime) | 33.40 s | 32.55 s |
| PBF (predictions only) | 26.17 s | 40.90 s |

- **This comparison is not fair:** SJF and backfill were given the profiled runtime (mean error 10.3 %); PBF used
  only predictions (mean error 34.4 %). Recomputed from `sched_*_seed*.csv`. The bias is against PBF.
- PBF beat SJF on seeds 2 and 3 and lost on seed 1: **not significant** with 3 seeds.
- PBF starved 2-GPU jobs: the worst reserved job per seed started 49.37 / 69.18 / 103.25 s after its first
  reservation, against ≤ 1.22 s under backfill.
- **How the jobs were made** (`lab_dual/trace_gen.py`): 6 synthetic users, each with a typical compute time of 1, 2, 4
  or 8 s; each job = typical × lognormal noise (σ 0.8), clipped to 0.5–16 s, plus start-up (about 2.2 s); model and
  batch picked at random, and the iteration count is set so the job lasts its drawn time (the model sets speed, not
  length); 30 % of jobs use 2 GPUs (actual 10 / 14 / 10); arrivals every 3 s on average; 8 past jobs per user as
  history (not run). **Limit:** 84–86 % of lab predictions were within 2× of the truth, against about 53 % on
  Helios, so the lab is easier to predict than Helios.
- **Simulator vs dual lab** (`simulator/validation_dual.csv`): avg JCT error 6.4 % (largest SJF seed 1, +17.7 %),
  makespan 2.4 %, policy ranking agreed in 18/18 pairs (one tie). Limit: jobs delayed past their reservation under
  backfill: lab 20/24/16, simulator 0.

### 6.3 Helios trace (Venus cluster; `simulator/`)
Setup (all experiments): per-VC queues, VC quota on the first day of the month, GPU jobs only.
- **E5** scale runs: VC `vcEwI`, six monthly windows (April–September 2020), load factor k = 1, 2, 4, 8, 144 runs
  (`results_e5.csv`).
- **P12 reproduction** (September, 25,416 jobs; `validate_p12.py`): SJF 21,514 s vs P12 21,095 s (+2 %);
  FIFO 73,652 s vs P12 64,702 s (+13.8 %, **cause not found**).
- **E10** (history April–August, 99,618 jobs): FIFO 73,652; SJF exact 21,514; backfill exact 20,714; PBF (R18) 36,724;
  PBF with perfect predictions 14,369 (theoretical ceiling) (`results_e10.csv`).
- **Fair baselines** (all with the same R18 predictions): PBF 36,724; SJF 45,956; backfill 69,032
  (`fair_baselines.csv`).
- **Root cause** (`rca_pbf.csv`): 53.3 % of predictions within 2× (multi-GPU 44.2 %); over-predicted multi-GPU jobs
  are 13.1 % of jobs but carry 71.7 % of the waiting. An ageing fix was tested and made it 20 % worse (44,120 s);
  correcting only under-predictions gave 15,793 s vs 15,295 s with all predictions perfect (isolation test,
  `simulator/RESULTS_v3.md` "RCA follow-up"; perfect-prediction run: `diag_e10_oracle.py`). **Limit:** the ageing
  and isolation scripts were not saved, so 44,120 s and 15,793 s cannot be re-run.
- **Leak fixed:** 144 jobs (0.14 %) still running on September 1 were in the history; after the fix R18 PBF =
  38,283 s.
- **E11** GBDT predictor (training 99,474 jobs): PBF 26,075 s (q 0.75). **Limit:** q and λ were chosen on September
  itself (not held out) → fixed in E12 (`e11_results.csv`, `e11_accuracy.csv`).
- **E12** held-out (tuned on August, September run once): PBF 21,983 s; QSSF 22,093 s (backfill adds 0.5 %); online
  SJF 43,010; online backfill 48,963. 19.8 % above P12's QSSF (18,349 s; not like-for-like: P12 also uses job names
  and its own simulator) (`e12_results_sep.csv`, `e12_tuning_aug.csv`).
- **E13** (September): BestEffortFIFO 21,383; PBF 21,983; QSSF 22,093 (`e13_results_sep.csv`).
- **E14** (four test months, each tuned on the month before; 92 runs, 81,367 test jobs; `e14_results.csv`,
  `e14_stats.csv`):

| Policy | Jun | Jul | Aug | Sep |
|---|---|---|---|---|
| FIFO | 26,451 | 17,428 | 35,165 | 73,652 |
| Backfill (exact, upper bound) | 14,594 | 13,676 | 17,169 | 20,714 |
| BestEffortFIFO | 14,003 | 12,534 | 18,520 | 21,383 |
| PBF | 14,805 | 12,840 | 22,634 | 21,983 |
| qssf_be | 14,089 | 12,616 | 18,978 | 46,305 |

  PBF − BestEffortFIFO: +1,506 s (paired bootstrap 95 % interval +1,125 … +1,898; 2,000 resamples, seed 0); VC-months
  won 18 vs 30. By the rule fixed before the run (≥ 3 of 4 months and interval excludes 0), **BestEffortFIFO is
  better than PBF and qssf_be.**
  Limits: one cluster; the interval is too narrow (jobs are not independent); Kueue simplified; tuning unstable
  (August grid 17,706–24,220 s); both policies leave some jobs waiting about 20 days (max wait 1.7–2.5 million s).

### 6.4 Dual-GPU lab, fair rerun (Option A), 2026-12-16 (`results_fair_seeds1-10/`, `lab_dual/results_fair/`)
Hardware: same PC as 6.2, 2 × NVIDIA RTX 4500 Ada, driver 582.16, PyTorch 2.11.0+cu128, 2-GPU mode DataParallel
(`run_log.txt`, `env_nvidia_smi.txt`). 30 runs (3 policies × seeds 1–10), 92.1 min, no errors in `run_log.txt`;
30 jobs in every schedule file (900 real job executions). Policy order rotated inside each seed (R26).
- **Fairness:** QSSF and PBF both used only the R18 predictor; BestEffortFIFO uses no runtime. No policy was given
  the true or profiled runtime (the flaw of 6.2 is removed).
- **Job lists:** made by `lab_dual/trace_gen.py` exactly as in 6.2; `trace_seed1-3.csv` are byte-identical to the
  first run (checked with `cmp`).
- **Prediction accuracy (PBF runs, 300 jobs):** 79.7 % within 2× of the actual run time; 17.0 % under-predicted
  (< 0.5×). Computed from `pred_s` and `end_s − start_s` in `sched_pbf_r18_seed*.csv`.

| Policy (mean of 10 seeds) | Avg JCT | Wait of 2-GPU jobs | Max wait | Makespan |
|---|---|---|---|---|
| BestEffortFIFO | 42.46 s | 73.33 s | 96.58 s | 179.49 s |
| QSSF (R18) | 37.58 s | 56.12 s | 130.78 s | 186.93 s |
| PBF (R18) | 36.36 s | 53.78 s | 129.45 s | 185.64 s |

Questions fixed before the run (R27, D15; metric avg JCT; win = lower on ≥ 9 of 10 seeds; `fair_pairs.csv`):

| Pair | Seeds PBF lower | Seeds other lower | Ties | Mean difference | Sign test p | Verdict |
|---|---|---|---|---|---|---|
| PBF vs BestEffortFIFO | 10 | 0 | 0 | 6.10 s | 0.002 | **PBF wins** |
| PBF vs QSSF | 5 | 5 | 0 | 1.22 s | 1.0 | **No significant difference** |

- **Not pre-registered (read from `fair_summary.csv`, D20):** BestEffortFIFO had lower makespan than PBF on 10 of 10
  seeds and lower max wait on 9 of 10; QSSF had lower avg JCT than BestEffortFIFO on 9 of 10 (p = 0.021).
- **Reading:** ordering by predicted GPU-time (QSSF and PBF) lowers avg JCT in the lab; the backfill part of PBF adds
  no measurable gain over QSSF. BestEffortFIFO protects the worst-waiting job and finishes the batch slightly sooner.
- **Contrast with Helios (6.3, E14):** there BestEffortFIFO beat PBF. Lab predictions were 79.7 % within 2×, Helios
  about 53 %. A likely explanation is prediction quality, but this was **not tested**; it is a hypothesis.
- **Script check (2026-12-16):** all 30 raw files re-checked independently of `analyse_fair.py`: same job set and
  arrival times as the traces, JCT/wait arithmetic, gang rule, no GPU used by two jobs at once, BestEffortFIFO rule
  (0 violations in 1,493 checks), QSSF order (0 in 1,383), no reservations for BestEffortFIFO/QSSF, all 120 summary
  values and the p-values. **No errors found.** PBF backfill does not count start-up twice (`decide(..., startup=0)`,
  R20). Design limits, not bugs: 181 of 250 PBF reservations were missed by > 1 s (prediction error); QSSF leaves a
  GPU idle when the first job needs 2; predictions differ slightly per policy (R18 learns from finished jobs).
- **The machine was slower than in the first run (6.2).** Jobs took 1.32–1.48× their profiled time (first run:
  1.10–1.14×). The same jobs (seeds 1–3) had the same median compute speed per iteration (ratio about 1.00), but
  start-up took about 1 s longer and some 2-GPU jobs ran up to 2× slower; e.g. PBF seed 3 avg JCT 22.57 s (first run)
  vs 43.08 s (fair rerun) on an identical job list. Cause: **Not captured.** Inside the fair rerun the slowdown hit
  all policies almost equally (1-GPU jobs: PBF and QSSF 1.41×, BestEffortFIFO 1.48×), so the within-run comparison
  holds. **Consequence: absolute numbers from 6.2 and 6.4 must not be compared or merged into one ranking.**
  Computed from `end_s − start_s` vs `est_s` in the `sched_*.csv` files of both runs.
- **Limits:** 30 synthetic jobs per seed from 8 model/batch combinations, 2 GPUs, one machine; GPU 0 also drove the
  display (969 MiB in use at start, same for all policies); sign test treats seeds as independent; each seed ×
  policy ran once (run-to-run noise not measured; it may explain part of the PBF vs QSSF 5–5 split).

### 6.5 Ranking by average JCT, per data set (lower is better)
No single data set ran all six policies fairly, so there is one ranking per data set.

| Data set | Ranking | Valid? |
|---|---|---|
| Fair lab rerun (6.4; 10 seeds) | PBF 36.36 ≈ QSSF 37.58 > BestEffortFIFO 42.46 s | Yes (FIFO, SJF, backfill not run) |
| First lab run (6.2; 3 seeds) | SJF 25.48 > PBF 26.17 > backfill 33.40 > FIFO 37.40 s | No: SJF and backfill had profiled runtimes |
| Helios Venus, September (E12 + E13) | BestEffortFIFO 21,383 > PBF (GBDT) 21,983 > QSSF (GBDT) 22,093 > SJF online 43,010 > backfill online 48,963 > FIFO 73,652 s | Yes (all use predictions or none); reference with true runtimes: backfill 20,714, SJF 21,514 s |
| Helios, 4 test months (E14) | BestEffortFIFO first and PBF second in every month (SJF and QSSF not in E14) | Yes |

Sources: `lab_dual/results_fair/fair_summary.csv`, 6.2 table, `simulator/e12_results_sep.csv`,
`simulator/e13_results_sep.csv`, `simulator/e14_results.csv`.

---

## 7. Decision log (every choice, who made it, why)

| # | Decision | By | Reason / source |
|---|---|---|---|
| D1 | Survey: peer-reviewed papers only, OpenAlex + arXiv | Team method doc | `PGC_Project23_Literature_Survey_Methodology (1).md` |
| D2 | E3 used only for calibration; E4 held out for validation | Our choice | Avoid fitting and testing on the same data |
| D3 | Helios Venus cluster; Philly trace not used (0.98 GB JSON) | Our choice | Size; Venus is the P12 reference |
| D4 | Per-VC queues, quota of the month's first day; VCs with quota < 8 skipped (E10 onward) | Our choice (as P12 §4.2.3 for queues) | `simulator/REQUIREMENTS.md` |
| D5 | PBF = R18 predictor + GPU-time order + EASY backfill on predictions | Our design | P12 left backfill as future work (`REQUIREMENTS_POLICY.md`, Motivation) |
| D6 | Lab users: noise σ = 0.8 to match Helios accuracy (target 56.4 % within 2×, an early Session 29 measurement; the later E10 analysis `rca_pbf.csv` gives 53.3 %) | Our choice | Achieved 84–86 % (first run) and 79.7 % (fair rerun) instead (limit, 6.2, 6.4) |
| D7 | In the first lab run SJF/backfill got profiled runtimes | Our choice then; now a known flaw | Fixed by the fair rerun (section 8) |
| D8 | E11: λ = 0.5 and q chosen on September | Our choice then; not held out | Replaced by E12 held-out tuning |
| D9 | E12 grid q ∈ {0.5, 0.75, 0.9} × λ ∈ {0, 0.5, 1}; ties → smaller q, larger λ | Fixed before the run | `run_e12.py` |
| D10 | Kueue modelled as queue order only (no quotas / cohorts / preemption) | Our choice | Named "Kueue-style" (R30.4) |
| D11 | "Big job" = ≥ 8 GPUs in starvation metrics | Our choice | `RESULTS_v3.md` E13 |
| D12 | E14 rule: ≥ 3 of 4 months won and 95 % interval excludes 0 | Fixed before the run | `REQUIREMENTS.md` E14 |
| D13 | Fair lab rerun = **Option A**: BestEffortFIFO, QSSF, PBF × 10 seeds (30 runs, ~85 min); R18 predictor for QSSF and PBF | **Team lead**, 2026-12-16 | One dual-GPU machine, 60–90 min available; both questions need only these 3 policies |
| D14 | FIFO, SJF, backfill not re-run in the lab | Follows D13 | FIFO uses no runtime (first-run FIFO already fair); fair SJF/backfill exist on Helios only |
| D15 | Rerun decision rule: a policy wins a pair if lower avg JCT on ≥ 9 of 10 seeds (sign test p = 0.021); else "no significant difference" | Fixed before the run | `REQUIREMENTS_POLICY.md` R27 |
| D16 | Policy order rotated inside each seed | Our choice | Spread machine drift over policies (R26.2) |
| D17 | Repo excludes `traces/`, `literature_survey/papers/`, `literature_survey/markdown_papers/` | Our recommendation, team lead pushes | Size limit; copyright |
| D18 | Project conclusion | **Open: team lead decides** | — |
| D19 | Fair-rerun results kept at `results_fair_seeds1-10/` (project root), analysed by `python analyse_fair.py ../results_fair_seeds1-10` from `lab_dual/`; folder not moved | Team lead placed it; not moved by the agent | Same results either way; `analyse_fair.py` accepts a folder argument |
| D20 | Makespan, max wait and QSSF vs BestEffortFIFO counts reported as extra, not as verdicts | Our choice | Only the two R27 questions were fixed before the run (rule 6) |

---

## 8. What remains (open items)

1. Fair lab rerun: **done** (section 6.4). Open: the fair-rerun code and results are not yet reviewed by the second
   agent (Antigravity); the simulator has not been compared with the fair-rerun runs.
2. **Project conclusion** (team lead): the lab (PBF beats BestEffortFIFO) and Helios (BestEffortFIFO beats PBF)
   disagree. Options include "prediction helps only when predictions are accurate" (would need a test, e.g. Helios
   with better predictions) or reporting both results side by side.
3. E14 on other Helios clusters (Saturn, Uranus): not run.
4. Course deliverables not done (review PGC-S2-F2): measured serial-vs-parallel speed-up of the simulator runs,
   JCT plots; fair-share scheduling and p95 waits not decided. Faculty scope not confirmed.
5. Unexplained: FIFO +13.8 % vs P12. Simulator misses head-delay under backfill (lab 60 vs simulator 0).
   Ageing / isolation scripts not saved.
6. Reviews (kept outside this repo, in the team lead's workspace): S3 replies not written; S4 (BestEffortFIFO, E13,
   E14) waiting for review; S1 to be closed; S2 findings F1–F4 open in the review ledger.
7. Survey gap: industry tools (Kueue, Volcano, Slurm) not covered.
8. Final report not written. Deck slide 4 needs the "exact runtime" note.

### What can and cannot be claimed today
- **Can:** a tested simulator checked on two real GPU set-ups (13.5 % and 6.4 % avg JCT error; 18/18 ranking pairs);
  P12 SJF reproduced within 2 %; PBF designed and tested fairly with held-out tuning over 4 months; Kueue-style
  BestEffortFIFO beat it (a negative result). In the fair dual-GPU lab rerun (10 seeds, pre-registered rule), PBF had
  lower avg JCT than Kueue-style BestEffortFIFO on 10/10 seeds; PBF and QSSF were not significantly different.
- **Cannot:** "PBF beats SJF in the lab" (not significant, biased test; SJF was not in the fair rerun); "backfill
  improves on QSSF" (5/5 split); "PBF is better than BestEffortFIFO" in general (Helios says the opposite); "the
  difference is caused by prediction accuracy" (not tested); one combined lab ranking of all six policies (the two
  lab runs ran at different machine speeds, 6.4); "our method beats industry or P12";
  "results hold across Helios" (one cluster); "we measured parallel speed-up"; "ML was used in the lab" (R18 only).

---

## 9. Change log of this file
- 2026-12-16: first version (single source of truth for the team).
- 2026-12-16: corrected the source of the 15,793 s isolation result (6.3).
- 2026-12-16: fair lab rerun results added (sections 1, 2, 3, 5, 6.4, 7 D19–D20, 8).
- 2026-12-16: script check and machine-slowdown finding added to 6.4; new 6.5 rankings per data set; D6 accuracy
  figures sourced (56.4 % target vs 53.3 % E10).

---

## 10. How to reproduce

Python 3.13 (used here), with `numpy`, `scikit-learn`, `matplotlib`, `pytest`; the labs also need `torch` with CUDA.
```
pip install numpy scikit-learn matplotlib pytest
```
**Helios trace** (not in the repo): download from https://github.com/S-Lab-System-Group/HeliosData and place it so
that this file exists: `traces/helios_raw/data/Venus/cluster_log.csv` (the scripts read
`traces/helios_raw/data/Venus/`).

Tests:
```
cd simulator
python -m pytest -q tests
python -m pytest -q tests_blind
cd ../lab_dual
python -m pytest -q
python -m pytest -q tests_blind
```
Experiments (each script's header says its inputs and outputs; results files already in the repo are the evidence,
do not overwrite them): `simulator/validate_p12.py`, `run_e10.py` … `run_e14.py`, `e14_stats.py`. E14 uses several
worker processes and took 911 s here.
Lab runs need the real GPUs: single GPU `lab_measurements/run_all.py`; dual GPU `lab_dual/run_dual.py`
(`LAB_STEPS.md`), fair rerun `lab_dual/run_dual.py --fair` (`LAB_STEPS_FAIR.md`).
