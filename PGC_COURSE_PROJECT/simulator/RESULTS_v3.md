# Simulator v3 results (2026-12-13): PBF in the simulator, dual-GPU validation, PBF on Helios

## Verification of the v3 code
- Requirements first: `REQUIREMENTS.md` section "v3" (R11 clarified, R22–R24, V3–V4, E10).
- Own tests `tests/test_pbf_sim.py` (17, red before the code). All tests: 56 passed (`python -m pytest -q`).
- Blind tests `tests_blind/test_blind_v3.py`: 28 tests written by an independent agent that read only the two
  requirement documents and the interface, never the code. 28 passed. Its assumptions: `tests_blind/AMBIGUITIES.md`.
- Regression: after the R11 change, `validation_E4.csv` is identical and `results_e5.csv` is identical in every
  column except `sim_s` (the simulator's own run time).

## V3/V4: simulator vs the real dual-GPU lab (E8) — `validate_dual.py` → `validation_dual.csv`
- Inputs from E6/E7 only (start-up 2.574 s = 2.196 s inside the job + 0.378 s median E6 launch gap).
- Mean |avg JCT error| 6.4 %, mean |makespan error| 2.4 % over 4 policies × 3 seeds.
- Policy ranking: 18/18 pairs agree (one pair is a simulator tie: seed 2 FIFO = backfill = 24.28 s).

## E10: PBF on Helios Venus, September 2020 — `run_e10.py` → `results_e10.csv`
25,416 jobs (per-VC queues, VC quota on 2020-09-01). PBF pre-history: 99,618 Venus GPU jobs, Apr–Aug 2020.

| Policy | Avg JCT (s) | Avg queue (s) | Queued jobs | Queue 1-GPU (s) | Queue multi-GPU (s) |
|---|---|---|---|---|---|
| FIFO | 73,652 | 62,065 | 14,586 | 56,644 | 69,342 |
| SJF (exact durations) | 21,514 | 9,926 | 8,327 | 8,897 | 11,308 |
| EASY backfill (exact durations) | 20,714 | 9,127 | 7,129 | 3,400 | 16,814 |
| **PBF (R18 predictor)** | **36,724** | 25,137 | 6,043 | 4,330 | **53,071** |
| PBF rule with perfect predictions (`diag_e10_oracle.py`) | 14,369 | 2,782 | Not captured | 1,298 | 4,774 |
| P12 Table 3: FIFO / SJF / QSSF | 64,702 / 21,095 / 18,349 | 52,933 / 9,325 / 6,580 | 15,336 / 8,353 / 3,713 | – | – |

Observations:
1. FIFO and SJF are the same numbers as the earlier P12 reproduction (`validate_p12.py`): the v3 change did not move them.
2. **PBF as built (median-of-last-5 predictor) loses on Helios**: avg JCT 36,724 s, worse than SJF (21,514 s) and
   P12's QSSF (18,349 s). Multi-GPU jobs suffer most (avg queue 53,071 s vs 11,308 s under SJF); 4,513 jobs started
   after their first reservation.
3. **The PBF rule itself is strong**: with perfect predictions the same rule (GPU-time order + EASY backfill) gives
   14,369 s, 33 % below exact SJF in the same simulator. This is an upper bound, not a practical result.
4. So the gap between 36,724 s and 14,369 s is caused by **prediction error**, and it hurts multi-GPU (gang) jobs most:
   the same starvation pattern seen in the dual-GPU lab (`../lab_dual/results_dual/OBSERVATIONS.md`, item 5).
5. Comparison with QSSF is indirect: QSSF numbers come from P12's own simulator (our FIFO is 14 % above P12's FIFO,
   our SJF 2 % above P12's SJF; cause of the FIFO gap not found). P12's predictor also uses job names and a GBDT model
   (`P12.md` lines 379, 399); the public Helios `cluster_log.csv` has no job-name column, so that part cannot be copied.

## What this means for the project (decision for the user)
- The lab result (PBF ≈ SJF on 2 GPUs) does **not** carry over to a 25,000-job production trace with the simple predictor.
- Candidate fixes, not implemented: (a) a starvation guard for gang jobs (ageing, or keep a reservation once given);
  (b) a better predictor from the fields Helios has (user, VC, GPU count, CPU count, submit hour).
- Update (later the same day): (a) was tested and refuted (RCA follow-up below); (b) was built as E11 (below).
- Correction: the "SJF (exact durations)" and "EASY backfill (exact durations)" rows use the true runtime, which a
  real scheduler does not know at submission (`P12.md` line 405 calls exact SJF an upper bound). They are upper
  bounds, not fair baselines. Fair baselines are in the section "Fair baselines" below.

## Root-cause analysis of PBF on Helios — `rca_pbf.py` → `rca_pbf.csv`
Ablation, each variant changes one thing; "pred" = the exact predictions PBF made at arrival.

| Variant | Order | Backfill | Avg JCT (s) | Avg wait (s) | Wait 1-GPU | Wait multi-GPU |
|---|---|---|---|---|---|---|
| A | exact runtime (SJF) | no | 21,514 | 9,926 | 8,897 | 11,308 |
| B | exact GPU time | no | 15,295 | 3,708 | 1,774 | 6,304 |
| C | exact GPU time | yes | 14,369 | 2,782 | 1,298 | 4,774 |
| D | predicted runtime | no | 45,956 | 34,369 | 11,728 | 64,763 |
| E | predicted GPU time | no | 36,656 | 25,069 | 4,330 | 52,911 |
| F | predicted GPU time (= PBF) | yes | 36,724 | 25,137 | 4,330 | 53,071 |

Prediction accuracy (pred / true): all 53.3 % within 2×; 1-GPU 60.0 %; multi-GPU 44.2 % (32.3 % more than 10× off).
Where PBF's waiting goes: multi-GPU jobs over-predicted by > 2× are 13.1 % of jobs but carry 71.7 % of all waiting
(avg wait 137,344 s vs 9,687 s for the same jobs under exact SJF). 4,513 jobs started after their first reservation
(2,834 multi-GPU; median delay 190,755 s). Most extra wait vs exact SJF is in vcJsw, vcvGl, vcEwI.
PBF vs exact SJF per job: 5,699 jobs wait less, 3,850 wait more, 15,867 the same.

## RCA follow-up: ageing test and isolation test
Both scripts ran from a temporary folder and are **not saved in the project**; the numbers below are copied from
their console output in this session.

**Ageing test (hypothesis: gang jobs starve, so ageing fixes it).** Prototype rule: priority = GPU time / (1 + wait / pred)
(HRRN-style), PBF otherwise unchanged.

| Run | Avg JCT (s) | Avg wait (s) | Wait 1-GPU | Wait multi-GPU | p99 wait | Max wait |
|---|---|---|---|---|---|---|
| PBF, no ageing | 36,724 | 25,137 | 4,330 | 53,071 | 789,177 | 1,765,072 |
| PBF + ageing | 44,120 | 32,533 | 19,962 | 49,408 | 757,257 | 2,053,923 |

Result: ageing makes the average worse (+20 %) and barely helps multi-GPU jobs. **Hypothesis refuted.**

**Isolation test.** Start from PBF's own predictions (order E, no backfill, 36,656 s) and replace one class of wrong
predictions with the true duration.

| Predictions corrected | Avg JCT (s) | Avg wait (s) |
|---|---|---|
| none (= variant E) | 36,656 | 25,069 |
| over-predicted (> 2×) | 25,806 | 14,219 |
| **under-predicted (< 0.5×)** | **15,793** | **4,206** |
| multi-GPU jobs only | 16,332 | 4,745 |
| 1-GPU jobs only | 33,623 | 22,036 |
| all (= variant B) | 15,295 | 3,708 |

Result: correcting only the **under-predictions** recovers almost all of the loss (15,793 s vs 15,295 s for perfect
predictions). Root cause: jobs predicted far too short jump the queue, then block the GPUs for a long time;
multi-GPU jobs are hit hardest. This is an oracle experiment (uses true durations): it locates the cause, it is not a result.

## Fair baselines — `fair_baselines.py` → `fair_baselines.csv`
SJF and EASY backfill given the **same predicted runtimes PBF uses** (R18 predictor, E10 history), so no policy sees
the true runtime.

| Policy | Avg JCT (s) | Avg wait (s) | Wait 1-GPU | Wait multi-GPU | Queued jobs | p99 wait |
|---|---|---|---|---|---|---|
| FIFO | 73,652 | 62,065 | 56,644 | 69,342 | 14,586 | 670,095 |
| SJF, exact runtime (upper bound) | 21,514 | 9,926 | 8,897 | 11,308 | 8,327 | 174,601 |
| Backfill, exact runtime (upper bound) | 20,714 | 9,127 | 3,400 | 16,814 | 7,129 | 162,994 |
| SJF, predicted runtime | 45,956 | 34,369 | 11,728 | 64,763 | 7,557 | 922,597 |
| Backfill, predicted runtime | 69,032 | 57,445 | 53,692 | 62,483 | 14,665 | 561,847 |
| **PBF** | **36,724** | 25,137 | 4,330 | 53,071 | 6,043 | 788,877 |

Result: on equal information PBF is the best of the three (−20 % vs SJF, −47 % vs backfill, −50 % vs FIFO).

## Leak found in E10: 144 pre-history jobs
E10's predictor history (Apr–Aug jobs) included **144 jobs that were still running on 2020-09-01**. Their durations
were not known on Sept 1, so using them is a leak (144 of 99,618 rows = 0.14 %). E11 excludes them and adds history
rows in finish-time order. With both changes, R18 PBF moves from 36,724 s to 38,283 s; the two changes were made
together, so their separate effects are **Not captured**.

## E11: GBDT runtime predictor for PBF — `run_e11.py` → `e11_results.csv`, `e11_accuracy.csv`
Requirements: `REQUIREMENTS.md` section "v4" (R25–R27, E11).
- Training: 99,474 Venus GPU jobs submitted Apr 1–Aug 31 that **ended before Sept 1**; September jobs join the
  rolling history only when they finish in the simulation.
- Features (all known at submission): GPU count, CPU count, node count, submit hour, weekday, VC, user, and the
  rolling user estimate P_R. Not used: state, start/end time, duration, queue (all known only after the run).
- Prediction = 0.5 × P_R + 0.5 × GBDT (P12 Algorithm 1; λ is not given in P12, **0.5 is our choice**).
- Two versions: q = 0.5 (predicts the median) and q = 0.75 (cautious: predicts on the long side).
- Each predictor is used for PBF, SJF and backfill alike.
- Verification: own tests `tests/test_gbdt_pred.py` (11, red before the code); all `tests/` 67 passed;
  blind v3 28 passed; blind v4 `tests_blind/test_blind_v4.py` 41 passed (written from the requirements only;
  assumptions in `tests_blind/AMBIGUITIES_v4.md`).

| Predictor | Policy | Avg JCT (s) | Avg wait (s) | Wait 1-GPU | Wait multi-GPU | Queued jobs | p99 wait |
|---|---|---|---|---|---|---|---|
| R18 (leak removed) | PBF | 38,283 | 26,696 | 4,398 | 56,631 | 6,119 | 831,303 |
| R18 | SJF | 47,207 | 35,620 | 11,888 | 67,480 | 7,608 | 887,278 |
| R18 | Backfill | 67,861 | 56,274 | 53,693 | 59,739 | 14,669 | 547,696 |
| GBDT q=0.5 | PBF | 30,942 | 19,355 | 4,994 | 38,633 | 6,027 | 483,481 |
| GBDT q=0.5 | SJF | 43,779 | 32,192 | 17,185 | 52,337 | 7,421 | 706,546 |
| GBDT q=0.5 | Backfill | 73,094 | 61,507 | 60,273 | 63,163 | 14,676 | 575,554 |
| **GBDT q=0.75** | **PBF** | **26,075** | **14,488** | 4,265 | **28,211** | 5,283 | **368,262** |
| GBDT q=0.75 | SJF | 34,679 | 23,092 | 8,444 | 42,757 | 6,697 | 673,402 |
| GBDT q=0.75 | Backfill | 60,005 | 48,417 | 44,486 | 53,695 | 14,319 | 443,427 |

FIFO and the exact-runtime upper bounds are unchanged (73,652 / 21,514 / 20,714 s).

Prediction accuracy (pred / true, % of jobs; `e11_accuracy.csv`):

| Predictor | Within 2× (all) | Under 0.5× (all) | Over 2× (all) | > 10× off (all) | Within 2× (multi-GPU) | Under 0.5× (multi-GPU) |
|---|---|---|---|---|---|---|
| R18 | 52.7 | 22.8 | 24.6 | 25.2 | 42.9 | 25.0 |
| GBDT q=0.5 | 49.9 | 23.6 | 26.5 | 24.8 | 41.5 | 26.1 |
| GBDT q=0.75 | 42.5 | 13.7 | 43.8 | 28.1 | 31.1 | 14.8 |

(R18 accuracy here differs slightly from the RCA section, 52.7 % vs 53.3 %, because the leak was removed.)

Observations:
1. With every predictor, **PBF beats SJF and backfill** that use the same predictions.
2. The cautious GBDT (q = 0.75) gives the best fair result: PBF 26,075 s, −32 % vs R18 PBF (38,283 s);
   multi-GPU wait halves (56,631 → 28,211 s); p99 wait 368,262 s, below FIFO's 670,095 s.
3. q = 0.75 is the **least accurate** predictor (42.5 % within 2×) but has the **fewest under-predictions**
   (13.7 % vs 22.8 %). This matches the isolation test: for scheduling, under-predictions are what matter.
4. GBDT q = 0.5 is not more accurate than R18, yet PBF improves 19 % (38,283 → 30,942 s). **Reason not tested.**
5. Still 42 % above P12's QSSF (18,349 s). Not a like-for-like comparison: P12 uses job names (absent in the
   public trace) and its own simulator (our FIFO is 14 % above P12's FIFO).

Limits:
- q = 0.5 / 0.75 and λ = 0.5 were chosen before the run, not tuned. Any tuning must use a held-out month
  (for example train Apr–Jul, tune on Aug), **not September**, or the result is fitted to the test data.
- One cluster (Venus) and one month (September 2020) only.
- No preemption; P12's other policies and Tiresias (F02) were not simulated.

## E12: held-out tuning, online baselines, QSSF without backfill — `run_e12.py` → `e12_tuning_aug.csv`, `e12_results_sep.csv`
Requirements: `REQUIREMENTS.md` section "v5" (R28, R29, E12). Reason: review PGC-S2-F1 (E11 baselines reused PBF's
predictions; no GBDT run without backfill; q = 0.75 had been chosen on September).
- **Tuning on August 2020** (train: 77,381 jobs submitted Apr 1–Jul 31 that ended before Aug 1; 17 VCs). Grid fixed
  before the run: q ∈ {0.5, 0.75, 0.9}, λ ∈ {0, 0.5, 1}; 36 runs. Chosen by lowest August avg JCT:
  PBF q = 0.75, λ = 0; QSSF q = 0.75, λ = 0; online SJF q = 0.75, λ = 0; online backfill q = 0.9, λ = 0.
  (λ = 0: the prediction is the GBDT output only; the user's rolling estimate is still one of its input features.)
- **Test on September 2020, run once** (train: the E11 set, 99,474 jobs; 16 VCs; 25,416 jobs). Every predicted run is
  online: it predicts at arrival and learns only from its own finished jobs.
- Verification: `tests/test_online_qssf.py` (7 tests, red before the code); all `tests/` 74 passed; blind 69 passed.
  Check: FIFO, exact SJF/backfill and R18 PBF give exactly the E11 values (73,652 / 21,514 / 20,714 / 38,283 s).

| Policy | Predictor | Avg JCT (s) | Avg wait (s) | Wait 1-GPU | Wait multi-GPU | Queued jobs | p99 wait |
|---|---|---|---|---|---|---|---|
| FIFO | – | 73,652 | 62,065 | 56,644 | 69,342 | 14,586 | 670,095 |
| SJF, exact runtime (upper bound) | – | 21,514 | 9,926 | 8,897 | 11,308 | 8,327 | 174,601 |
| Backfill, exact runtime (upper bound) | – | 20,714 | 9,127 | 3,400 | 16,814 | 7,129 | 162,994 |
| PBF | R18 | 38,283 | 26,696 | 4,398 | 56,631 | 6,119 | 831,303 |
| QSSF (no backfill) | R18 | 38,309 | 26,722 | 4,398 | 56,691 | 6,119 | 831,390 |
| SJF, online | R18 | 51,334 | 39,747 | 24,511 | 60,201 | 8,707 | 805,150 |
| Backfill, online | R18 | 87,418 | 75,831 | 85,337 | 63,070 | 14,663 | 444,769 |
| **PBF** | **GBDT q=0.75, λ=0** | **21,983** | **10,396** | 2,074 | **21,568** | 5,422 | 178,329 |
| QSSF (no backfill) | GBDT q=0.75, λ=0 | 22,093 | 10,506 | 2,074 | 21,825 | 5,428 | 178,329 |
| SJF, online | GBDT q=0.75, λ=0 | 43,010 | 31,423 | 12,463 | 56,876 | 6,912 | 821,672 |
| Backfill, online | GBDT q=0.9, λ=0 | 48,963 | 37,376 | 25,196 | 53,728 | 13,612 | 441,096 |

Observations:
1. **PBF's backfill adds almost nothing:** PBF 21,983 s vs QSSF 22,093 s (−0.5 %); with R18 38,283 vs 38,309 s.
   In August several grid points gave identical PBF and QSSF values (e.g. 17,706 s). The gain over the baselines comes
   from the predictor and the GPU-time order, not from backfilling. (Answers PGC-S2-F1.) Why backfill so rarely fires
   is **not tested**.
2. With held-out tuning, PBF improves on the E11 best (26,075 s, tuned on September) by 15.7 %, because λ = 0 won on
   August. It is 19.8 % above P12's QSSF (18,349 s), not 42 %; still not like-for-like (P12 uses job names and its
   own simulator; our FIFO is 13.8 % above P12's).
3. PBF with predictions (21,983 s) is 2.2 % above SJF with exact runtimes (21,514 s).
4. Online SJF and online backfill are much worse than PBF/QSSF with every predictor (43,010 and 48,963 s with GBDT).
5. Parallel run: 47 runs in 767 s wall time with 8 worker processes; the runs' own times add up to 4,512 s. This is
   **not** a measured speedup (runs inside a busy pool are slower than alone); the serial-vs-parallel measurement is
   still to do (PGC-S2-F2).

Limits: one cluster (Venus); tuned on one month (August), tested on one (September); grid of 9 points only;
August and September have different VC quotas (e.g. vcJsw 0 GPUs in August, 200 in September); limits of PGC-S2-F3 apply.

## E13: Kueue-style BestEffortFIFO (REQUIREMENTS.md v6, R30; 2026-12-16)

Setup: as E12 September (Venus, per-VC queues, quota of 2020-09-01, 25,416 jobs). `run_e13.py`, 5 worker processes,
150 s wall time. Sources: `e13_results_sep.csv`, `e13_run_log.txt`. PBF and QSSF use E12's August choice
(q 0.75, λ 0); nothing was tuned on September. Consistency check: FIFO, exact backfill, PBF and QSSF are equal to
`e12_results_sep.csv` on every E12 column. "Big" = jobs with ≥ 8 GPUs (7,384 jobs; our choice of threshold).
BestEffortFIFO is a simplified model of Kueue's default queueing (R30.4): no quota-vs-placement split, no cohort
borrowing, no preemption, no priorities.

| Run | Runtime info | Avg JCT (s) | Avg wait | Wait 1-GPU | Wait multi | Queued | p99 wait | Wait big (≥8) | p99 wait big | Max wait |
|---|---|---|---|---|---|---|---|---|---|---|
| FIFO | none needed | 73,652 | 62,065 | 56,644 | 69,342 | 14,586 | 670,095 | 79,676 | 826,756 | 884,189 |
| Backfill (exact runtime, upper bound) | exact | 20,714 | 9,127 | 3,400 | 16,814 | 7,129 | 162,994 | 23,456 | 365,323 | 652,392 |
| **Kueue-style BestEffortFIFO** | **none** | **21,383** | **9,795** | 2,189 | **20,007** | **5,237** | **144,610** | **29,012** | **518,864** | 1,708,268 |
| PBF | GBDT q=0.75, λ=0 | 21,983 | 10,396 | **2,074** | 21,568 | 5,422 | 178,329 | 30,967 | 639,085 | 2,515,105 |
| QSSF (no backfill) | GBDT q=0.75, λ=0 | 22,093 | 10,506 | 2,074 | 21,825 | 5,428 | 178,329 | 31,345 | 639,085 | 2,515,105 |

Observations:
1. **BestEffortFIFO, which uses no runtime prediction, beats PBF on average JCT:** 21,383 s vs 21,983 s
   (PBF is 2.8 % higher). It is 3.2 % above exact-runtime backfill (20,714 s) and 3.4× better than FIFO.
2. It is also better than PBF on avg wait, multi-GPU wait, queued jobs, p99 wait, big-job wait, big-job p99 wait and
   maximum wait. PBF is better only on 1-GPU wait (2,074 vs 2,189 s, 5.3 % lower).
3. **Starvation is real but not worse than PBF:** BestEffortFIFO's maximum wait is 1,708,268 s (19.8 days), about
   twice FIFO's 884,189 s (10.2 days); PBF's is 2,515,105 s (29.1 days).
4. Consequence for the project claim: on this trace and month, the gain of PBF over FIFO is matched by an
   industry-default rule that needs no predictor. The value of the GBDT predictor is **not** shown by E13.

Limits: one cluster (Venus), one month (September); Kueue simplified as stated above; limits of E12 and PGC-S2-F3 apply.

## E14: four test months: does prediction help once blocking is removed? (REQUIREMENTS.md v7, R31; 2026-12-16)

Setup: Venus, test months June–September 2020; each month's PBF and `qssf_be` settings tuned on the month before
(model trained on jobs that ended before the tuning month), retrained, then the test month run once. 92 runs,
8 worker processes, 911 s wall time. Sources: `e14_results.csv`, `e14_tuning.csv`, `e14_run_log.txt`,
`e14_jobs.csv.gz` (per-job JCT), `e14_stats.csv` (from `e14_stats.py`). Decision rule fixed before the run
(REQUIREMENTS.md E14.3). Consistency: September PBF chose q 0.75, λ 0 again and gave 21,983 s, equal to E12/E13.

Avg JCT (s) per test month (lower is better):

| Run | Jun | Jul | Aug | Sep |
|---|---|---|---|---|
| FIFO | 26,451 | 17,428 | 35,165 | 73,652 |
| Backfill (exact runtime) | 14,594 | 13,676 | 17,169 | 20,714 |
| **Kueue-style BestEffortFIFO** (no prediction) | **14,003** | **12,534** | 18,520 | 21,383 |
| PBF (GBDT, tuned on previous month) | 14,805 | 12,840 | 22,634 | 21,983 |
| `qssf_be`: predicted order + BestEffort fill (GBDT, tuned) | 14,089 | 12,616 | 18,978 | 46,305 |
| PBF chosen (q, λ) | 0.75, 0.5 | 0.9, 0 | 0.9, 0 | 0.75, 0 |
| `qssf_be` chosen (q, λ) | 0.9, 0.5 | 0.5, 0 | 0.75, 0.5 | 0.9, 0.5 |

Decision rule (paired bootstrap over jobs, difference = A − B, negative = A faster):

| Question | Months won | Mean difference, all 81,367 test jobs | 95 % interval | VC-months won | Decision |
|---|---|---|---|---|---|
| PBF (A) vs BestEffortFIFO (B) | A 0, B 4 | +1,506 s | +1,125 … +1,898 s | A 18, B 30 | **BestEffortFIFO better** |
| `qssf_be` (A) vs BestEffortFIFO (B) | A 0, B 4 | +7,942 s | +7,229 … +8,689 s | A 24, B 20 | **BestEffortFIFO better** |

Per month, PBF − BestEffortFIFO: Jun +802 s (+527 … +1,113), Jul +306 (+157 … +533), Aug +4,114 (+3,289 … +4,988),
Sep +601 (−347 … +1,503). `qssf_be` − BestEffortFIFO: Jun +86 (−128 … +312), Jul +82 (+33 … +135),
Aug +458 (+264 … +656), Sep +24,922 (+22,597 … +27,254).

Observations:
1. **Kueue-style BestEffortFIFO had the lowest avg JCT of the three practical policies in all four months.** By the
   rule fixed in advance, it is better than PBF on this cluster.
2. **Prediction did not add value once blocking was removed:** `qssf_be` lost to BestEffortFIFO in every month. In
   June–August the gap was small (86–458 s); in September the setting chosen on August (q 0.9, λ 0.5) gave 46,305 s,
   with multi-GPU jobs waiting 78,974 s on average. Even without September, `qssf_be` won no month.
3. **Tuning is unstable.** PBF's August grid spans 17,706–24,220 s; the setting chosen on one month is often not
   good on the next (`qssf_be` August grid 18,475–19,070 s, then 46,305 s on September).
4. BestEffortFIFO even beat exact-runtime backfill in June and July (14,003 vs 14,594 s; 12,534 vs 13,676 s), so
   "exact backfill" is an upper bound for backfill only, not for every policy.
5. Starvation: BestEffortFIFO's longest wait was 1.8 M s in August and 1.7 M s in September; PBF's was larger in
   July, August and September (1.86 M, 2.15 M, 2.52 M s).

Limits: one cluster (Venus); the job-level bootstrap treats jobs as independent, which they are not in a queue, so
the intervals are too narrow (stated before the run); the "3 of 4 months" part of the rule does not have this
problem and holds 4 of 4. June has the least training data. Kueue simplified (R30.4). The simulator-vs-lab error
(PGC-S2-F3) applies to absolute numbers.
