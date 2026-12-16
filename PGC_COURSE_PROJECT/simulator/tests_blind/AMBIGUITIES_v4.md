# Ambiguities in REQUIREMENTS.md "v4: GBDT runtime predictor for PBF" (R25–R27)

Written for `tests_blind/test_blind_v4.py` from the requirement text only (no implementation read).
Each entry: what the text leaves open, and what the tests assume.

1. **R25 – exact key set of `feat`.** The text lists the five fields to fill and five fields that must never appear,
   but does not say whether other submission-time keys (e.g. `gpu_num`, `user`) may also be present.
   Assumed: the five listed keys must be present with the stated values; extra keys are allowed as long as none of
   the forbidden ones appear and no value depends on post-run columns (tested by changing only
   start/end/duration/queue and requiring identical `feat`).
2. **R25 – which CSV rows `load_helios` keeps and how jobs are identified.** Filtering rules (state, gpu_num, time
   window) and the mapping from `job_id` to `Job.id` are not part of v4. Assumed: rows with `state = COMPLETED`,
   `gpu_num >= 1` and `duration > 0` are kept with `vc/start/end = None`; jobs are matched by `user` (unique per row
   in the test CSV), not by id.
3. **R25 – types.** "`cpu_num` (int)" etc. Assumed Python `int` or a numpy integer is acceptable (not `bool`, not float);
   `vc` is `str`.
4. **R25 – time zone.** `hour`/`weekday` taken from the `submit_time` string as written (no time-zone conversion).
5. **R26 – start-up time.** The interface contract shows no `startup_s` argument. Assumed default start-up is 0, so
   `end − start = duration`; the call-order tests compare the `add` runtime with `rec.end − rec.start` from the result
   rather than with `duration`, so they hold either way. The lam=1 end-to-end test assumes start-up 0.
6. **R26 – "other policies ignore predictor".** Assumed this means the predictor is never called (`predict`/`add`
   call list stays empty) and results are identical to a run without it, with `pred = None`.
7. **R26 – "at queue entry".** Assumed every job enters the queue on arrival and is predicted exactly once, including
   jobs that start immediately; `add` is called exactly once per finished job with the `Job` object.
8. **R26 – object identity.** Assumed `simulate` calls `predict`/`add` on the object passed in (no internal clone), so
   after the run the caller's predictor contains the finished jobs. (Only the last end-to-end test depends on this.)
9. **R27.1 – ties in `end_ts`.** The text does not say how rows with equal `end_ts` are ordered in the rolling
   history. Tests avoid ties.
10. **R27.1 – median of an even count.** "Identical to R18" but R18 is defined in another file; whether the median of an
    even count is the mean of the two middle values or one of them is not stated here. Tests use odd counts only.
11. **R27.1 – default level.** "default = 1.0 s, used only if empty" cannot be reached with a trained GBDT (training
    needs rows). Not tested.
12. **R27.1 – user `None`.** Assumed a job with `user = None` has no user+n entry and falls back to the n level.
13. **R27.1 – rolling-window size per level.** Read as: user+n level = last 5 runtimes; n level and all level = every
    runtime ever seen (not last 5).
14. **R27.2 – `ln(P_R)` as model input at prediction time.** Training defines the causal feature; for `predict` the text
    says only "with `P_R` from the current rolling history" (in R27.3). Assumed the same current `P_R` (same `q`) is
    also the `ln(P_R)` model input at prediction time. The two leakage tests depend on this.
15. **R27.2 – training-feature `q`.** Assumed `ln(P_R)` for training rows uses the predictor's own `q` (median at 0.5).
16. **R27.2 – `end_ts ≤ submit_ts` boundary.** Equality is included per the text; not tested at the exact boundary.
17. **R27.2 – is `duration` consistent with `end_ts − submit_ts`?** Not required by the text. Tests always build
    consistent rows (`end_ts = submit_ts + duration`) except the hand-checkable P_R set, where `end_ts` is chosen to
    give a known order (rows "end" after `submit_ts` but not at `submit_ts + duration`). Assumed the predictor uses the
    `duration` field as runtime and `end_ts` only for ordering/causality.
18. **R27.3 – lam and training.** Assumed `lam` does not affect training, so models with the same rows, `q` and `seed`
    give the same `P_M` for any `lam`; this lets the test check `p_lam = lam·p_1 + (1 − lam)·p_0` exactly (rel 1e-9).
19. **R27.3 – "missing `feat` fields are treated as missing values"** includes `feat = None` and an empty dict; assumed
    neither raises. An unseen `num_gpus` is likewise assumed not to raise.
20. **R27.4 – clone of a clone / `add` after clone.** Assumed both directions are independent (original's later
    `add` calls are not visible in the clone, and vice versa) and clones of the same parent do not share history.
21. **R27 – `train_rows` mutation.** Not stated; assumed the caller's list and dicts are not modified (as for
    `history` in R23).
22. **R27 – default arguments.** Assumed `QSSFPredictor(rows)` equals `QSSFPredictor(rows, q=0.5, lam=0.5, seed=0)`.
23. **GBDT property thresholds** (vc effect within 2×, q=0.75 ≥ q=0.5 on the mean of 40 probes, leakage test ratio > 10)
    are test design choices, not numbers from the requirements; the synthetic data make them hold by a wide margin
    for any correct quantile GBDT with the stated settings.
