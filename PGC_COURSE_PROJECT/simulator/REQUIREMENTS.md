# GPU Cluster Scheduling Simulator — Requirements (v1)

Written **before** the code. Tests in `tests/` are derived from these rules, with expected
values worked out by hand in each test's comments, not copied from program output.

## Inputs
- **R1 Cluster.** `servers × gpus_per_server` GPUs. Each GPU has `slots_per_gpu` slots (1 = exclusive; >1 = time-sharing).
- **R2 Job.** `id, arrival (s), num_gpus, duration (s of compute when alone), est (s; estimate used by SJF/backfill, default = duration)`.

## Execution
- **R3 Gang.** A job starts only when *all* its `num_gpus` GPUs can be given at the same moment. It keeps the same GPUs until it ends (no partial start, no migration, no preemption).
- **R4 Locality.** A job with `num_gpus ≤ gpus_per_server` must run on one server. A job with more GPUs must take `num_gpus / gpus_per_server` whole, fully free servers (`num_gpus` must be a multiple of `gpus_per_server`, else the job is rejected).
- **R5 Placement.** `best_fit` (default): the fitting server with the fewest free slots; `first_fit`: the lowest-index fitting server. Ties → lowest index. Inside a server: least-loaded GPUs, ties → lowest index.
- **R6 Startup.** Each job first spends `startup_s` seconds starting (not using the GPU, not slowed by sharing), then computes.
- **R7 Sharing.** While `m` jobs compute on the same GPU, each progresses at rate `1 / slowdown[m]` (`slowdown[1] = 1`). A multi-GPU job uses the worst (largest) `m` among its GPUs.
- **R8 Event order.** At equal times: finishes first, then arrivals (in input order), then scheduling decisions.

## Policies (non-preemptive)
- **R9 FIFO.** Queue in arrival order. Start the head while it fits; if the head does not fit, nobody starts (head-of-line blocking).
- **R10 SJF.** Same as FIFO, but the queue is ordered by `est` (ties → arrival order).
- **R11 Backfill (EASY).** FIFO order. If the head is blocked, it gets a reservation at the *shadow time* (earliest time it fits, from the predicted end times of running jobs). A later job may start now only if it fits now and `now + startup_s + est ≤ shadow time`, so the head is never delayed.

## Outputs (metrics)
- **R12 Per job:** `start, end, wait = start − arrival, jct = end − arrival`, assigned GPUs.
- **R13 Summary:** `avg_jct, avg_wait, makespan (last end − first arrival)`,
  `utilization = GPU-busy-seconds / (total GPUs × makespan)` (a GPU is busy while ≥ 1 job computes on it),
  `frag_gpu_s` = ∫ free GPUs dt over the times when some waiting job needs ≤ the free GPUs but cannot be placed (R4),
  `jain` = Jain's index of per-job slowdown `jct / duration`.

## Invariants (must hold for every run)
- **I1** No GPU ever holds more jobs than `slots_per_gpu`.  **I2** `start ≥ arrival`.  **I3** Every accepted job finishes.
- **I4** With `slots_per_gpu = 1`, `end − start = startup_s + duration`.  **I5** FIFO never starts a job before an earlier-arriving one.

## Lab validation (SDLC verification against real hardware)
- **V1** Inputs only from independent lab files: durations from `profile.csv` (E1), slowdown from `interference.csv` (E2),
  `startup_s` calibrated on the fixed 12-job trace (E3) only.
- **V2** Prediction checked on the 40-job traces (E4, never used for calibration): error % of avg JCT per run,
  and whether the policy ranking matches the real runs.

## Real-trace ingestion (v2, written before `gpusim/traces.py`)
Source: Helios public trace (SenseTime, SC'21), `cluster_log.csv` + `cluster_gpu_number.csv` per cluster.
- **R14 Job filter.** Select rows whose `vc` matches (if given) and whose `submit_time` lies in `[start, end)` (if given). Of those,
  drop `gpu_num < 1` (CPU-only; counted as `cpu_only`) and rows with `duration ≤ 0` or empty `start_time` (never ran; `no_run`).
  All terminal states are kept (COMPLETED, CANCELLED, FAILED, TIMEOUT, NODE_FAIL): each held its GPUs for `duration` s.
- **R15 Job mapping.** `id = job_id`, `num_gpus = gpu_num`, `duration = duration` field (s),
  `arrival = submit_time − start` (or − earliest kept submit if no `start`). Output ordered by (arrival, file order).
  `est = duration` (oracle: the trace has no user estimates; stated assumption). Real queue delay `start_time − submit_time`
  is returned per job for reference only.
- **R16 Cluster.** For a VC and a date, GPUs = that VC's quota in `cluster_gpu_number.csv` on that date;
  `gpus_per_server = 8` (Helios nodes hold 8 GPUs); `servers = quota / 8`; a quota not a multiple of 8 is an error.
- **R17 Load scaling.** `scale_arrivals(jobs, k)` returns copies with `arrival / k` (k > 0); `num_gpus`, `duration`, `est`
  unchanged. k = 1 is the real load; k > 1 raises the offered load k-fold without changing job sizes.

## Experiment E5 (scale)
- Cluster Venus, VC with the most GPU jobs, several 7-day submit windows. Cluster per R16 (date = window start).
- Grid: policy ∈ {fifo, sjf, backfill} × placement ∈ {best_fit, first_fit}; `slots_per_gpu = 1`, `startup_s = 0`
  (trace durations already include start-up). Load factor k ∈ {1, 2, 4, 8} (R17): at k = 1 the VC quota showed
  no queueing (first run, Apr 2020 window), so policies can only be compared under higher load.
  Report R13 metrics, rejected count, and real Slurm avg wait (reference only).

## PBF in the simulator + dual-GPU validation (v3, written before the code)
Policy rules R18–R21 are defined in `../lab_dual/REQUIREMENTS_POLICY.md` (lab version). v3 brings them into `simulate`.
- **R11 clarified.** The shadow time uses *predicted* end times of running jobs: `start + startup_s + est`.
  (v1 code used the true remaining time; both are equal when `est = duration` and `slots_per_gpu = 1`,
  which holds for every E5 and P12 run.) If a running job is past its predicted end, its predicted end is in the past.
- **R22 Job user.** `Job` has an optional `user` (default `None`). `load_helios` fills it from the `user` column.
- **R23 PBF policy** (`policy="pbf"`). Extra inputs: `history` = list of `(user, num_gpus, runtime_s)`, oldest first
  (pre-history; the caller's list is not modified), and `pred_default` (s, default 1.0).
  1. **Prediction (R18).** When a job enters the queue, `pred` = R18 predictor on the history known at that moment:
     the pre-history plus every job that finished at or before that time (R8: finishes come before arrivals).
     A finishing job adds `(user, num_gpus, end − start)`; `end − start` includes start-up, so `pred` does too.
  2. **Order (R19).** Queue sorted by `(num_gpus × pred, arrival, input order)`. The head starts while it fits (R3–R5).
  3. **Backfill (R20).** If the head is blocked: shadow = earliest predicted end of a running job at which the head fits,
     where predicted end = `start + pred` (no extra `startup_s`, because `pred` includes it). Later jobs, in queue order,
     may start now if they fit now and `now + pred ≤ shadow`. Shadow = ∞ if the head can never fit.
  4. `est` is not used by PBF.
- **R24 Measurement** (backfill and pbf). Per job record: `pred` (pbf only, else `None`), `reserved` = the **first** finite
  shadow time computed while the job was the blocked head (else `None`), `head_delay = max(0, start − reserved)` (else `None`).
  Summary adds `head_delayed` = number of jobs with `head_delay > 0`.

## Lab validation 2 (dual GPU, E8)
- **V3 Inputs** only from E6/E7 files, never from E8 outcomes: duration = `iters × ms_per_iter / 1000` with
  1-GPU ms = mean over both GPUs and reps (`profile_gpu.csv`), 2-GPU ms = mean of `scaling.csv` rows with `gpus = 2`;
  `startup_s` = mean of `wall_s − iters × ms / 1000` over E6 **plus** the median gap between consecutive E6 jobs
  (`t_start` of a job − `t_end` of the previous one: process exit and launch, which `wall_s` does not cover).
  Cluster 1 server × 2 GPUs, `slots_per_gpu = 1`. Baselines: `est = duration`. PBF: `history` = `history_seed<N>.csv`,
  `pred_default = (mean wall_s − compute) + 2`, as in `dual_scheduler.py`. Jobs, users, arrivals from `trace_seed<N>.csv`.
- **V4 Check** against `sched_<policy>_seed<N>.csv`: error % of avg JCT and makespan per run, and whether the simulated
  policy ranking (by avg JCT) matches the lab ranking per seed (pairwise agreement out of 6 pairs).

## Experiment E10 (PBF on Helios)
- Same setup as the P12 reproduction (`validate_p12.py`): Venus, September 2020, per-VC queues, VC quota on 2020-09-01.
  Policies fifo, sjf, backfill (both with exact durations, as in P12) and pbf (predictions only).
- PBF pre-history: all Venus GPU jobs submitted 2020-04-01 to 2020-08-31 (the window P12 trains on, `P12.md` line 403),
  as `(user, num_gpus, duration)` in submit order, shared by every VC run. Report avg JCT, avg queue, queued jobs
  next to P12 Table 3 (FIFO, SJF, QSSF).

## v4: GBDT runtime predictor for PBF (QSSF-style, P12 §4.2.2; written before the code)
Source design: P12 Algorithm 1 (`P12.md` lines 348–376, 381, 399): priority `P = N × (λ·P_R + (1−λ)·P_M)`,
`P_R` = rolling estimate from the user's past jobs, `P_M` = GBDT estimate. P12 uses job names; the public Helios trace
has none, so name matching is left out. P12 gives no value for λ: **λ = 0.5 (our choice)**.
- **R25 Job features.** `Job` has an optional `feat` dict (default `None`). `load_helios` fills it with the fields known
  **at submission** only: `vc` (str), `cpu_num` (int), `node_num` (int), `hour` (0–23) and `weekday` (0 = Monday) of
  `submit_time`. It must never contain `state`, `start_time`, `end_time`, `duration` or `queue` (known only after the
  job runs; `queue` = start − submit, checked on 5,000 rows).
- **R26 Pluggable predictor.** `simulate(..., predictor=None)`. For `policy="pbf"` with a `predictor`, it replaces the
  R18 predictor (`history`, `pred_default` ignored): at queue entry `pred = predictor.predict(job)`; when a job finishes,
  `predictor.add(job, end − start)` (same moments as R23.1). Everything else in R23/R24 is unchanged. Other policies
  ignore `predictor`.
- **R27 `gpusim/gbdt.py`: `QSSFPredictor(train_rows, q=0.5, lam=0.5, seed=0)`.**
  `train_rows`: finished historical jobs, dicts with `user, num_gpus, vc, cpu_num, node_num, hour, weekday,
  submit_ts, end_ts, duration` (s). Duration > 0 for every row.
  1. **Rolling estimate `P_R(user, n)`** from the rolling history (per `(user, n)` the last 5 runtimes; per `n` all;
     all jobs). Same fallback order as R18: user+n → n → all → default (default = 1.0 s, used only if empty).
     `q = 0.5` → median at every level (identical to R18). Other `q` → nearest-rank quantile `sorted(x)[ceil(q·len(x)) − 1]`.
     The rolling history starts with all `train_rows` in `end_ts` order; `add(job, runtime)` appends `(job.user,
     job.num_gpus, runtime)`.
  2. **GBDT estimate `P_M`**: scikit-learn `HistGradientBoostingRegressor(loss="quantile", quantile=q,
     random_state=seed)`, other settings default, trained once at construction on target `ln(duration)`. Features:
     `num_gpus, cpu_num, node_num, hour, weekday`, `vc` and `user` as categorical (codes fitted on `train_rows`; a value not
     seen in training is treated as missing), and `ln(P_R)` computed for each training row from training rows with
     `end_ts ≤` its `submit_ts` only (no future information). `P_M = exp(model output)`.
  3. **Prediction** `predict(job)` = `lam·P_R + (1 − lam)·P_M` (seconds, > 0), with `P_R` from the current rolling
     history. Missing `feat` fields are treated as missing values.
  4. `clone()` returns a predictor that shares the trained model but has its own copy of the rolling history
     (so per-VC runs cannot see each other's September jobs).
- **E11 (Helios, written before the run).** Setup as E10 (Venus, September 2020, per-VC queues, quota of 2020-09-01).
  Training/pre-history = Venus GPU jobs submitted 2020-04-01 … 2020-08-31 that ran **and ended before 2020-09-01**
  (144 jobs still running on Sept 1 are excluded; E10 had included them, a 0.14 % leak). One model per `q`, trained once;
  each VC run uses `clone()`. Predictors: R18 (rerun on the clean history), GBDT `q = 0.5` (normal), GBDT `q = 0.75`
  (cautious). For each predictor: PBF, and SJF / backfill with `est` = that predictor's PBF `pred` (fair baselines).
  Report avg JCT, avg wait, wait 1-GPU / multi-GPU, queued jobs, p99 wait, and prediction accuracy (within 2×, < 0.5×,
  > 2×) next to FIFO, the exact-runtime upper bounds and P12 QSSF (18,349 s).

## v5: online baselines, QSSF without backfill, held-out tuning (PGC S2, 2026-12-16; written before the code)
Reason: review PGC-S2-F1 (`CLAUDE_ANTI-GRAVITY/sessions/PGC/archive/2026-12-16_S2.md`). In E11, SJF and backfill reused
PBF's predictions (made from a history that grew in PBF's finish order), and no GBDT run without backfill existed.
- **R28 Online prediction for SJF and backfill.** `simulate(..., online=False)`. Default `False`: SJF and backfill use
  `est` exactly as before (R9–R11; R26 "other policies ignore predictor" still holds). With `online=True` and
  `policy` `"sjf"` or `"backfill"`:
  1. Each job gets `pred` at queue entry and the predictor learns at finish, at the same moments and from the same
     source as PBF (R23.1 with `history`/`pred_default`, or R26 with `predictor`). The run learns only from **its own**
     finishes.
  2. SJF orders the queue by `(pred, arrival, input order)` (runtime, not GPU time).
  3. Backfill keeps FIFO order; shadow and the fit test use `start + pred` and `now + pred ≤ shadow`, as R23.3
     (no extra `startup_s`).
  4. `est` is not used. `fifo` ignores `online` (its order needs no prediction).
- **R29 QSSF policy** (`policy="qssf"`): always online, predictions as R23.1 / R26. Queue sorted by
  `(num_gpus × pred, arrival, input order)`, as PBF (R19), but **no backfill**: if the head does not fit, nothing
  starts (as FIFO/SJF). `est` is not used.
- **R24 extended.** `pred` is recorded for every run that predicts (pbf, qssf, and sjf/backfill with `online=True`);
  `None` otherwise. `reserved`/`head_delay` as before (backfill and pbf only).
- **E12 (Helios, held-out tuning; written before the run).** Venus, per-VC queues, quota of the first day of the month,
  VCs with quota < 8 skipped (as E10/E11). Training rows: GPU jobs that ran and **ended before** the month starts
  (as E11).
  1. **Tune on August:** train on jobs submitted 2020-04-01 … 2020-07-31 that ended before 2020-08-01; simulate
     August 2020. For each predicted policy (PBF, QSSF, online SJF, online backfill) pick the `(q, λ)` from the grid
     with the lowest August avg JCT (tie: smaller `q`, then larger `λ`). Grid in `run_e12.py`, fixed before the run.
  2. **Test on September once:** retrain on Apr 1 … Aug 31 (ended before Sept 1, the E11 training set) with each
     policy's chosen `q`; run September once with the chosen `λ`. September results are not used for any choice.
  3. Also report on September: FIFO, SJF/backfill with exact runtime (upper bounds), and every predicted policy with
     R18 (no tuning), all online. Metrics as E11.

## v6: Kueue-style BestEffortFIFO baseline (2026-12-16; written before the code)
Reason: the user asked for an industry baseline. Kueue's default queueing strategy, quoted from
https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/ : "`BestEffortFIFO`: Workloads are ordered the same way as
`StrictFIFO`. However, older Workloads that can't be admitted will not block newer Workloads that fit in the available
quota." `StrictFIFO` orders "first by priority and then by `.metadata.creationTimestamp`". Our `fifo` already blocks
like `StrictFIFO` (head blocked -> nothing starts).
- **R30 BestEffortFIFO policy** (`policy="befifo"`):
  1. The queue stays in arrival order (arrival, input order). Helios has no job priority, so all jobs count as equal
     priority and the order is creation time only (our choice).
  2. If the head fits it starts (as FIFO). If the head does not fit, every later job that fits **now** starts, scanned
     in arrival order, at the same moment; jobs that do not fit keep their place.
  3. No reservation and no runtime is used: no shadow, `est`, `history` and `predictor` are ignored; `pred`,
     `reserved` and `head_delay` stay `None`. A blocked head can therefore be delayed without limit (starvation).
  4. "Fits" = the normal placement test (R4, R5) on the actual GPUs. This is a simplification (our choice): real
     Kueue admits on the team's quota count and kube-scheduler then places the pods; cohort borrowing, preemption,
     requeue back-off and priorities are not modelled. Reports must call it "Kueue-style BestEffortFIFO", not Kueue.
- **E13 (Helios, written before the run).** September 2020, Venus, per-VC queues and quotas exactly as E12; E12 files
  are not overwritten. Runs: FIFO, backfill with exact runtime, `befifo`, and PBF and QSSF with GBDT at the settings
  E12 chose on August (q 0.75, lambda 0; no new tuning, so September is still not used for any choice).
  Metrics as E12, plus starvation metrics: avg wait of jobs with >= 8 GPUs, p99 wait of jobs with >= 8 GPUs, and the
  maximum wait. Consistency check: FIFO, backfill and the two GBDT rows must equal E12 `e12_results_sep.csv`.

## v7: does prediction help once blocking is removed? Four test months (2026-12-16; written before the code and runs)
Reason: E13 found Kueue-style BestEffortFIFO (no prediction) 2.8 % below PBF on one month. E13 cannot say whether
prediction helps once a blocked head no longer holds the queue, and one month cannot show how stable a 2.8 % gap is.
- **R31 Predicted order + BestEffort fill** (`policy="qssf_be"`): queue order as QSSF/PBF (R19, R29:
  `(num_gpus × pred, arrival, input order)`); predictions made and learned online as R23.1 / R26 (`pred` recorded, R24);
  if the head does not fit, every later job that fits now starts, scanned in that order, at the same moment
  (as R30.2); no reservation (`reserved`, `head_delay` stay `None`); `est` is not used.
- **E14 (Helios Venus; written before the run).** Test months June, July, August, September 2020. For test month M:
  tuning month = M − 1; tuning model trained on GPU jobs submitted 2020-04-01 … start of M − 1 that ended before
  M − 1 starts; the `(q, λ)` with the lowest avg JCT on M − 1 is chosen from E12's grid (tie: smaller q, larger λ);
  test model retrained on jobs submitted 2020-04-01 … start of M that ended before M; M is run once. Per-VC queues and
  quotas from the first day of each month; VCs with quota < 8 skipped (as E12).
  1. Tuned policies: PBF and `qssf_be`. Test runs: FIFO, backfill with exact runtime (upper bound), `befifo`,
     PBF and `qssf_be` with their chosen settings. Metrics as E13. Per-job JCT of every test run is saved.
  2. Consistency: September PBF must equal E12/E13 (21,983 s) if the same setting is chosen on August.
  3. **Decision rule (fixed before the run).** "A is better than B" only if (a) A has the lower avg JCT in at least
     3 of the 4 test months **and** (b) the 95 % interval of the avg-JCT difference over all test jobs of the four
     months (paired bootstrap over jobs: 2,000 resamples, seed 0, percentile interval) does not contain 0.
     Otherwise: "no clear difference". Questions: (i) PBF vs `befifo`; (ii) `qssf_be` vs `befifo` = does prediction
     add value once blocking is removed. Also reported, not used for the decision: per-month intervals and per-VC wins.
  4. Known limits stated in advance: jobs in one queue are not independent, so the job-level bootstrap interval is too
     narrow (optimistic); June has the least training data (April only for tuning, April–May for testing);
     one cluster only; Kueue simplified as R30.4; simulator-vs-lab error (PGC-S2-F3) is larger than the gaps measured.
