# Our policy: Prediction-driven gang-aware Backfill (PBF) — Requirements

Written **before** `predictor.py` and the PBF part of `policy.py`. Tests in `tests/test_predictor.py` and
`tests/test_pbf.py` follow these rules; expected values are worked out by hand in the test comments.
Rules R3, R9–R11 (gang, FIFO, SJF, EASY backfill) are in `../simulator/REQUIREMENTS.md` and are reused unchanged.

## Motivation (with sources)
- P12 (Helios, SC'21) predicts each job's GPU time from history, including the user (`P12.md` lines 346, 377, 381),
  and ranks jobs by GPU time because gang jobs block small jobs (line 346).
- P12 left backfill out: "Integration of backfill with our QSSF service will be considered as future work" (line 405).
- PBF adds EASY backfill driven by the *predicted* runtimes and measures when wrong predictions delay the reserved job.

## Rules
Scope: one server with 2 GPUs; the trace generator only creates 1- or 2-GPU jobs, so a job that can never fit
(simulator R4 would reject it) cannot occur in E8. R11 here is the strict form used in the simulator: a backfilled
job must end by the shadow time (standard EASY also allows longer jobs on GPUs the head will not need; with one
2-GPU server that case cannot arise).
- **R18 Predictor.** `predict(user, ngpu, history, default)`; `history` = list of `(user, ngpu, runtime_s)` of jobs
  that have already finished (oldest first). Only finished jobs are used (no future information).
  1. If the user has jobs with the same `ngpu`: median runtime of the **last 5** of them.
  2. Else, if any job has the same `ngpu`: median runtime of all of them.
  3. Else, if history is not empty: median runtime of all jobs.
  4. Else: `default`.
- **R19 Priority.** The queue is ordered by predicted GPU time `ngpu × predicted runtime`, smallest first;
  ties → arrival order (the `arrival` field; the queue is given in arrival order). Head-of-line rule as R9 (start the
  head while it fits; gang rule R3). Backfill candidates (R20) are tried in this same GPU-time order.
- **R20 Backfill on predictions.** As R11 (EASY), but every runtime is the *prediction*: running jobs end at
  `start + prediction`; a later job may start now only if it fits now and `now + prediction ≤ shadow time`.
  The prediction already includes start-up (history runtimes are measured end − start), so the scheduler calls
  `decide(..., startup=0)` for PBF; a non-zero `startup` is added exactly as in R11 (`now + startup + prediction`).
  Jobs started in the same decision count as running (end = `now + startup + prediction`). `info["shadow"]` is set
  only when the head is still blocked after starting what fits; if the head can never fit, shadow = ∞.
- **R21 Measurement** (done by the scheduler loop in `dual_scheduler.py`, not by `decide`, which only reports the
  current shadow). For each job that is ever the blocked head, record its **first** reserved time (shadow).
  `head_delay = max(0, actual start − first reserved time)`; > 0 means a wrong prediction delayed it.
  Also record per job: prediction, and `overtook` = number of earlier-arrived jobs still waiting when it started.

- **R22 Same predictor for every policy (fair rerun; written 2026-12-16, after the first lab run).**
  1. `predict(user, ngpu, history, default, q=0.5)`: the same levels and fallback order as R18. `q = 0.5` → the
     median (exactly R18). Any other `q` → **nearest-rank** quantile `sorted(x)[ceil(q·n) − 1]`, where `n` = number
     of values at that level. This is the same definition as the Helios predictor (`../simulator/REQUIREMENTS.md`
     R27.1), so the lab and the simulator use one rule. Example: values 1, 2, 3, 4 and q = 0.75 → ceil(3) = 3 → 3.
     Valid range: 0 < q ≤ 1 (the lab uses only 0.5 and 0.75); other q is not supported, as in the simulator.
  2. `dual_scheduler.py --pred exact | r18 | q75` sets which runtime the policy sees: `exact` = the profiled
     estimate (upper bound); `r18` = R22.1 with q = 0.5; `q75` = R22.1 with q = 0.75. Without `--pred`: `exact`
     for fifo / sjf / backfill and `r18` for pbf (the first lab run). With `--pred`, the output file is
     `sched_<policy>_<pred>_seed<N>.csv`.
  3. `run_dual.py --fair` runs sjf, backfill and pbf with `r18`, then with `q75`, seeds 1–3, on the same traces as
     the first run; it stops if `results_dual/profile_gpu.csv` or `scaling.csv` is missing.

## v2: fair rerun with six policies and ten seeds (written 2026-12-16, before the code; plan approved by the user)
Reason: the first lab run gave SJF and backfill the profiled runtime (mean error 10.3 %) and PBF only predictions
(34.4 %), recomputed from `results_dual/sched_*_seed*.csv`. Review PGC-S2-F4: `dual_scheduler.py` overwrote
`trace_seed*.csv`, and `--pred` / `--fair` had no tests. The user approved: 6 policies, 10 seeds, R18 only (q75 not
run), seeds split across up to 3 lab machines.
- **R23 QSSF in the lab** (`policy="qssf"`, as simulator R29): queue sorted by `(ngpu × est, arrival)` as R19, where
  `est` is the prediction (default `--pred r18`); the head starts while it fits; **no backfill**: if the head does not
  fit, nothing else starts. No shadow is reported.
- **R24 Kueue-style BestEffortFIFO in the lab** (`policy="befifo"`, as simulator R30): queue in arrival order; every
  job that fits now starts, scanned in arrival order (the head first, then later jobs if the head is blocked). No
  runtime, no reservation, no shadow; `est` and `pred` are not used for the decision.
- **R25 Trace safety (fixes F4).**
  1. Trace generation moves unchanged into `trace_gen.make_trace(seed, njobs, p2, users, speed, startup)`; the random
     calls stay in the same order, so seeds 1–3 must reproduce `results_dual/trace_seed1..3.csv` and
     `history_seed1..3.csv` exactly (tested).
  2. `dual_scheduler.py --out DIR` writes all outputs to DIR (default `results_dual`, the first-run behaviour).
  3. Before writing `trace_seedN.csv` / `history_seedN.csv`, every existing copy in DIR and in `results_dual/` is
     compared value by value (as CSV text); any difference stops the run with an error. An identical file is not
     a change, so first-run files are never altered. Dry (logic-test) runs write `trace_seedN_dry.csv` /
     `history_seedN_dry.csv` and are compared only with their own earlier dry copy.
  4. Output name `sched_<policy><tag>_seed<N>.csv`; `tag = _<pred>` only when `--pred` is given **and** the policy
     uses runtimes (sjf, backfill, qssf, pbf). fifo and befifo never get a tag (they use no runtime).
- **R26 Fair run** (`run_dual.py --fair [--seeds 1-10] [--policies befifo,qssf,pbf]`), replacing R22.3.
  **Plan change (2026-12-16, approved by the user as "Option A"):** only one dual-GPU machine and 60–90 min are
  available (2.8 min per run, measured from the first run's `run_log.txt`), so the default policies are the three the
  two questions of R27.2 need: befifo, qssf, pbf (10 seeds = 30 runs, about 85 min). fifo, sjf and backfill can still
  be run with `--policies`. Not re-run in the lab: fifo (uses no runtime, so the first run's fifo seeds 1–3 are already
  fair) and sjf/backfill with predictions (fair comparison only on Helios: fair baselines, E12).
  1. Policies from `--policies` (default befifo, qssf, pbf; any of fifo, befifo, sjf, backfill, qssf, pbf).
     sjf, backfill, qssf and pbf all run with `--pred r18`.
  2. Seeds from `--seeds` (`1-4` or `5,6,7`; default 1–10). Order: seed by seed; inside a seed the policy list is
     rotated by `(seed − 1) mod (number of policies)` (our choice, so a slow drift of the machine does not always hit
     the same policy). If time runs out the run may be stopped between seeds; incomplete seeds are left out (R27.5).
     A session may stop between runs; finished runs are skipped on restart.
  3. Outputs in `results_fair/`; inputs `results_dual/profile_gpu.csv` and `scaling.csv` from the first run must
     exist (same job speeds, so the same traces); the run stops otherwise.
  4. Both GPU names must contain `RTX 4500 Ada` (the first-run machine), else stop; `--any-gpu` overrides and the
     override is logged.
  5. At the end: `results_fair_seeds<first>-<last>.zip` (seed list in the name).
- **R27 Analysis and decision rule** (`analyse_fair.py`; fixed before any fair run).
  1. Per seed and policy: avg JCT (main metric), avg wait of 2-GPU jobs, max wait, makespan.
  2. Questions: (i) PBF vs BestEffortFIFO (does prediction help?); (ii) PBF vs QSSF (does backfill add anything?).
     All other pairs present in the data are reported as well, without a verdict.
  3. A policy **wins** a pair if its avg JCT is lower on at least 9 of the 10 seeds (two-sided sign test,
     p = 0.021 at 9 of 10). Otherwise: "no significant difference", even if the mean favours one side. Equal JCT
     (|difference| < 0.01 s) counts as a tie and is dropped from the sign test, which is reported.
  4. With fewer than 10 seeds the script reports the sign-test p-value and says that the rule was not applied.
  5. A seed is used only if every policy found in the data has a run for it; others are listed and left out.

## Verification
- `tests/` (22 tests, written by the developer before the code; red step seen).
- 2 quantile tests added in Session 33 (`test_q50_...`, `test_q75_...`): 22 + 2 = 24.
- R22.1 (2026-12-16): 6 tests added to `tests/test_predictor.py` before the fix; all 6 failed on the old linear
  `quant()` (red), all pass after the nearest-rank change (green): 24 + 6 = 30. After review PGC-S1-F1, the
  formula-based test was replaced by hand-worked values and a single-value test was added: 31.
  `tests_blind/` 63 passed.
- v2 (R23–R27, 2026-12-16): 21 tests in `tests/test_fair.py`, written before the code (red: modules missing), then
  green: `tests/` 52 passed (31 + 21), `tests_blind/` 63 passed. The tests include that seeds 1–3 regenerate
  `results_dual/trace_seed1..3.csv` and `history_seed1..3.csv` exactly. Dry run on a copy
  (`run_dual.py --fair --dry --quick --seeds 1-3`, 9 runs, 6.9 min): rotation as R26.2, first-run files unchanged
  (checksums), restart skipped all 9 runs, befifo/qssf made no reservation, `analyse_fair.py --dry` reported
  "rule not applied (3 seeds < 10)"; a changed `trace_seed1.csv` stopped a real (non-dry) run before any job started.
- `tests_blind/test_blind.py`: 63 tests written by an independent agent that read only the two requirement
  documents and the interface contract, never the code or `tests/`. All 63 passed. Its 8 ambiguity notes were
  resolved by the wording above (startup in R20, ∞ shadow / never-fit scope, R21 owner, candidate order, ties).

## Lab experiment E8-PBF (dual GPU)
- Same 30-job traces as the baselines (seeds 1–3); every job has a synthetic `user` (6 users).
- Each user has a typical compute time (1, 2, 4 or 8 s); each job = typical × lognormal noise (σ = 0.8), clipped to
  0.5–16 s. σ = 0.8 is chosen so that "median of the user's recent jobs" is within 2× of the truth for roughly half
  the jobs, close to what we measured on Helios Venus (56.4 % within 2×; analysis in claude_sessions.md, Session 29).
- Pre-history: 8 past jobs per user from the same generator (not run; runtime = start-up estimate + compute time),
  so the predictor has data at the start; finished jobs are added as the run goes on.
- Baselines SJF and backfill use the exact runtime estimate (upper bounds, as in P12 line 405); PBF uses predictions.
- PBF runs go **last**, after all baseline runs, so a failure cannot cost baseline data.
