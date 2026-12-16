# Website blind tests: ambiguities and interpretations (rule Q6)

Written by the independent blind tester, 2026-12-17, from `REQUIREMENTS_WEB.md` (v1) and the interface contract
only. Tests: `website/tests_blind/test_blind_web.py`. Each item: rule, question, interpretation used.

1. **WG1 / WG2 (code scan, registry).** The code-scan part of WG1 and the registry module of WG2 need the page code
   and module names, which the blind tester may not read. *Interpretation:* only the displayed-value part is tested
   (all 120 per-seed values and 12 means of `fair_summary.csv` must appear in page-4 tables). Code scan and registry
   checks are left to the developer tests.
2. **WG5 (one label per result block).** "Result block" has no observable boundary in `AppTest`. *Interpretation:*
   each phase-1 page must show its expected label(s) (page 1: "Measured on real GPUs"; page 2: "Simulated"; page 4:
   "Measured on real GPUs" and "Not fair (first lab run)") in an element that also carries an icon (emoji or
   `:material/...:`). "Exactly one per block" is not tested.
3. **WG6, W4.5 ("in the same block" / "next to it").** Not observable without block boundaries. *Interpretation:*
   the limit text must appear on the same page. Page 4: "synthetic", "independent", "profiled". Page 1: at least one
   limit word.
4. **WG9 ("shows the README 8 cannot-claim list").** The list belongs to page 7 (phase 2). *Interpretation:* not
   tested for phase 1; instead no phase-1 element may state one of the cannot-claims, unless the element contains
   "cannot" or "not tested" (quoting the list is allowed).
5. **W1.1 (gang rule).** Must the word "gang" appear? *Interpretation:* the gang rule must be stated, either as
   "gang" or in words ("all its GPUs ... at once"). The problem statement is the shortest text element that states it;
   at most 3 sentences; must also mention GPUs and waiting.
6. **W1.4 (link to page 7).** Page 7 is phase 2 and not built, so a page link to it cannot exist yet.
   *Interpretation:* only links to pages 2 and 4 are tested; a page-7 card without a link is acceptable.
7. **W2.2, W2.5, W2.6 (golden runs of the example).** Run parameters are fixed in the design file, which the blind
   tester may not read. *Interpretation:* 1 server x 4 GPUs, `startup_s = 0`, history = `website/data/example_history.csv`
   as (user, ngpu, runtime_s), `online=True` for SJF/backfill by default (W2.3), `online=False` with the true-runtime
   switch. Expected (avg JCT, avg wait, makespan): FIFO 6.6/3.4/11, SJF 4.4/1.2/8, EASY backfill 6.8/3.6/10,
   QSSF 6.0/2.8/11, PBF 5.8/2.6/11, BestEffortFIFO 5.8/2.6/8; true runtime: SJF 4.4/1.2/10, backfill 5.0/1.8/11.
   With these settings no two default policies give identical schedules, so the W2.6 "identical pair" sentence test
   is empty (passes trivially).
8. **W2.4 (compare selectbox values).** The contract names keys `cmp_a`/`cmp_b` but not the option values.
   *Interpretation:* values are the policy ids (`fifo`, ..., `befifo`), labels shown through `format_func`.
   "Same clock" = if two charts are shown, their frame names are equal; if one chart, it is animated.
9. **W2.5 with the true-runtime switch on.** Should the summary table switch SJF/backfill to true-runtime values?
   WG8 forbids ranking true-runtime rows against prediction-based ones. *Interpretation:* the table may keep the
   predicted values (observed behaviour), or show true-runtime values only in rows labelled "Upper bound".
   Observation: with the switch on, the SJF tab shows "Runtime information used: true runtime" while its rule line
   still reads "Shortest (predicted) runtime first." (not tested; for the developer to check).
10. **A4 (one frame per event).** Is there an extra initial frame? *Interpretation:* frame count >= number of distinct
    event times (FIFO example: times 0, 2, 4, 5, 7, 8, 11 = 7).
11. **A6 (captions).** Caption format unknown. *Interpretation:* every "t = <number>" in the FIFO tab after stepping
    forward must be one of the FIFO event times above.
12. **W4.3 (replay data).** Times may be drawn as absolute end or as bar length. *Interpretation:* for seed 3 PBF,
    every job's `end_s` or `end_s - start_s` (±0.05 s) appears in the figure data, and all 30 job ids appear.
13. **W4.4 (definition of "within 2x").** *Interpretation:* 0.5 <= pred_s / (end_s - start_s) <= 2; "under 0.5x" =
    ratio < 0.5. This gives 239/300 = 79.7 % and 51/300 = 17.0 %, matching the requirement.
14. **W4.5 (content of the slowdown note).** README 6.4 has both the fact (jobs took 1.32-1.48x their profiled time
    vs 1.10-1.14x in the first run) and the consequence (absolute numbers must not be compared). *Interpretation:*
    the note must state that the machine was slower (word "slow") and the consequence.
15. **W4.6 (what the first-run section shows).** Only the label and reason are required. *Interpretation:* the section
    also shows the README 6.2 avg JCT means (37.40, 25.48, 33.40, 26.17 s, recomputed from
    `lab_dual/results_dual/sched_*_seed*.csv`), in a table separate from fair-rerun values (WG7).
16. **WG4 (read-only).** Hashing the whole project is slow. *Interpretation:* all files outside `website/` and
    `traces/` are hashed (SHA-1 under 5 MB, size + mtime above) before and after visiting the three pages and using
    the main widgets.
