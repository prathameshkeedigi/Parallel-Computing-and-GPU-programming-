# Ambiguities found while writing `test_blind_v3.py`

Sources read: `simulator/REQUIREMENTS.md` (R1–R13, v3 section) and `lab_dual/REQUIREMENTS_POLICY.md` (R18–R21) only.
Each point lists the interpretation the tests assume.

1. **Median of an even count (R18).** Not defined. Assumed: mean of the two middle values (as `statistics.median`).
   Used in `test_r23_predictor_rules_1_2_3` (median of 10..60 = 35).
2. **Past predicted end and `reserved` (R11 clarified, R24).** "Its predicted end is in the past" is read literally:
   the shadow can be earlier than `now`, and that value is stored as `reserved`. An implementation that clamps the
   shadow to `now` would fail `test_r24_reserved_can_be_past_predicted_end` (reserved 5, not 10). The backfill
   outcome in `test_r11_overrun_job_blocks_backfill` is the same under both readings.
3. **Shadow = ∞ (R23.3).** With R4 rejection, an accepted job always fits once all running jobs end, so no
   trace can make an accepted head "never fit". Not tested directly; only tested that a rejected job does not block
   (`test_r23_pbf_rejected_job_does_not_block`). Assumed: `reserved` stays `None` while the shadow is ∞ ("first
   **finite** shadow").
4. **When a shadow is computed.** Assumed: at every scheduling decision (after finishes/arrivals) where the head is
   still blocked after starting what fits, including the moment a job becomes head because the jobs before it
   started (e.g. job A at t=10 in the order trace). R24 reserved values depend on this.
5. **"Job enters the queue" (R23.1).** Assumed: at its arrival time, also for jobs that start at once; every pbf job
   therefore has a numeric `pred`. Pred is fixed at entry and never recomputed.
6. **Order of simultaneous finishes in history.** If two jobs finish at the same time, the order in which they are
   appended (matters for "last 5") is not stated. No test depends on it.
7. **User `None` in the predictor.** Not stated whether `None` is a user of its own for R18 rule 1. All pbf tests give
   every job a user, except the trivial default-pred tests where the history is empty.
8. **R24 for fifo / sjf.** R24 names backfill and pbf only. Not stated whether fifo/sjf records have
   `pred/reserved/head_delay = None` or whether `head_delayed` exists for them. Not tested.
9. **`head_delay` when `reserved` exists and the job starts exactly at it.** Assumed `0.0` (a number, not `None`),
   and not counted in `head_delayed`.
10. **History default.** `history=None` assumed to mean an empty pre-history (pred = `pred_default`).
11. **Ties in GPU time (R23.2).** Key `(num_gpus × pred, arrival, input order)`; tests check that ties are broken by
    arrival (not by pred or size) and then by input order (not by job id or duration).
12. **R23.3 backfill candidate order.** "In queue order" assumed to be the same GPU-time order; with 1 × 2 GPUs at most
    one candidate fits, so no test depends on it.
13. **`rejected` type.** Assumed a list of ids in input order (`== [1]`).
