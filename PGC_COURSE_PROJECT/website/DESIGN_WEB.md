# Project 23 Website: Design (v2)

**v2 (2026-12-17):** section 12 moves the user interface to React + FastAPI; **approved by the team lead on 2026-12-17**.

**Status:** v1, written 2026-12-17, **approved by the team lead on 2026-12-17** ("start now"). Implements `website/REQUIREMENTS_WEB.md` v1
(approved 2026-12-16, with defaults OD1–OD5). No website code exists yet. Only the example data files in
`website/data/` were written in this phase.

Every design choice made by the agent is marked *(our choice)*. Every check named here was run on 2026-12-17 with
the scripts in the agent's scratch folder; their results are quoted, and the same checks become tests (section 9).

---

## 1. Findings from design checks (affect the build)

| # | Finding | Consequence |
|---|---|---|
| F1 | `simulator/validate_dual.py` runs its whole validation at import time and **rewrites `simulator/validation_dual.csv`** | The website must **never import it**. The lab-trace mapping (W3.2) is re-written in `website/core/lab_trace.py` and proven equal by a golden test (G2) |
| F2 | Re-written mapping (profile ms/iter from E6/E7, start-up 2.5737 s, `pred_default` 4.1957 s) reproduces `sim_avg_jct` and `sim_makespan` of all **12 of 12** rows of `validation_dual.csv` | W3.2 is feasible without touching the simulator |
| F3 | Every (GPU count, model, batch) in the fair-rerun traces (`results_fair_seeds1-10/trace_seed1-10.csv`) exists in the first-run profiles (`lab_dual/results_dual/profile_gpu.csv`, `scaling.csv`) | Playground can simulate all 10 fair seeds |
| F4 | The fair rerun ran on a slower machine (README 6.4), but the profiles come from the first run | Playground results on fair seeds will **not** match page 4 numbers. Page 3 says so in words (W3.5 label "Simulated", plus this note) |
| F5 | All README numbers used by the site recompute exactly from their CSVs (E4 13.5 % / 3.9 % / −43.5 % / 11 of 12; dual 6.4 % / 2.4 % / +17.7 % / 18 of 18 with 1 tie / 20-24-16; accuracy 79.7 % / 17.0 % of 300 jobs; fair means; fair pairs) | Facts registry (section 4) is computable |
| F6 | P12 values (64,702 / 21,095 / 18,349 s) and the two unsaved-script values (44,120 s, 15,793 s) exist only as text in `simulator/RESULTS_v3.md` (lines 26, 78, 89) | Stored in `website/data/reference_values.csv` with their source line; a test checks that the text is still there |
| F7 | Streamlit 1.56.0 has `st.navigation`, `st.Page`, `AppTest`, and theme keys incl. `chartCategoricalColors`, `baseRadius`, `buttonRadius`, `borderColor`, `showWidgetBorder`, `headingFontSizes` (from `streamlit config show`) | Theme set in `config.toml` (D17) |
| F8 | The simulator does not output the queue order. It does output `Rec.pred` (prediction at queue entry) | The displayed queue is sorted by the documented keys (R9, R10, R19, R29, R30) using `Rec.pred`. A test checks the display against the simulator's starts (T-A3) |
| F9 | In the first lab run, SJF and backfill sorted by the exact profiled runtime `est_s`, not by the prediction (`lab_dual/dual_scheduler.py` line 4, `PRED` default "exact") | Measured replays of first-run SJF / backfill sort the displayed queue by `est_s` (`loaders.uses_exact`); test T-A3 passes on all first-run files |
| F10 | The lab loop reads the clock, adds arrived jobs, decides, launches, then logs `start_s`, and sleeps 0.05 s (`dual_scheduler.py`). A job that arrived up to about 0.05 s before a logged start may have arrived after that decision (seen: fair QSSF seed 3, J28 arrived 1 ms before J16's logged start) | For measured runs, a job that arrived less than 0.05 s before a start is not counted as passed over (`frames.POLL_S`). Effect: no "started ahead of" caption for that start; it can never create a false caption |

---

## 2. Architecture

```
website/
  app.py                    entry: st.navigation over 8 st.Page objects, theme, shared CSS
  .streamlit/config.toml    theme (section 6); run `streamlit run app.py` from website/
  pages/                    one file per page, Streamlit calls only, no logic, no numbers
    p1_home.py  p2_learn.py  p3_playground.py  p4_lab.py
    p5_validation.py  p6_helios.py  p7_findings.py  p8_method.py
  core/                     pure Python, no Streamlit import (unit-testable)
    paths.py                repo paths; adds ../simulator to sys.path; imports gpusim
    loaders.py              typed CSV readers, one function per data set (section 3)
    facts.py                facts registry (section 4)
    policies.py             policy registry: id, name, rule text, colour, runtime info
    lab_trace.py            trace → gpusim.Job mapping (F1, F2)
    sim_runner.py           calls gpusim.simulate; time limit; returns records + metrics
    upload.py               upload checks (W3.3)
    frames.py               animation frames from records or sched CSV rows (A2–A5)
    captions.py             fact-only captions (A6)
    figures.py              Plotly figure builders (animation, bars, tables)
  ui/components.py          badge, card, highlight, limit note, table, animation block
  design/tokens.py          all design values (section 6); palette_validation.txt
  data/                     example_jobs.csv, example_history.csv, reference_values.csv,
                            claims.csv (can / cannot claim text), banned_phrases.txt
  tests/  unit/  pages/  golden/  browser/      (section 9)
  test_logs/                red / green runs, screenshots
  requirements.txt          streamlit==1.56.0, plotly==6.7.0, pandas, pytest
```

- **Data flow:** CSV files → `core/loaders.py` → `core/facts.py` / `core/frames.py` → `core/figures.py` →
  `ui/components.py` → `pages/*`. Pages never open files and never compute.
- **Simulator use:** only `gpusim.Job` and `gpusim.simulate`, imported through `core/paths.py` (Q4).
- **Caching:** loaders use `st.cache_data` through a thin wrapper in `ui/`, so `core/` stays Streamlit-free
  *(our choice)*.

---

## 3. Data contracts

All paths are relative to `PGC_COURSE_PROJECT/`. Loaders check that the columns exist; a missing column is an error
shown on the page, never a silent default.

| ID | File(s) | Columns used | Computation | Rules |
|---|---|---|---|---|
| DS1 | `lab_dual/results_fair/fair_summary.csv` | seed, policy, avg_jct_s, avg_wait_2gpu_s, max_wait_s, makespan_s | per-seed table; 10-seed mean per policy | W4.1 |
| DS2 | `lab_dual/results_fair/fair_pairs.csv` | a, b, a_lower, b_lower, ties, mean_diff_a_minus_b_s, sign_test_p, question, verdict | as stored; `question = yes` → pre-registered, else "not pre-registered" | W1.2, W4.1, W4.2 |
| DS3 | `results_fair_seeds1-10/sched_{befifo,qssf_r18,pbf_r18}_seed{1..10}.csv` | job, ngpu, submit_s, start_s, end_s, gpus, pred_s, est_s, reserved_s, head_delay_s | replay frames; accuracy = share of PBF jobs with 0.5 ≤ pred_s / (end_s − start_s) ≤ 2, and share < 0.5 | W4.3, W4.4 |
| DS4 | `lab_dual/results_dual/sched_{fifo,sjf,backfill,pbf}_seed{1,2,3}.csv` | jct_s, wait_s, ngpu | first-run means (avg JCT; wait of 2-GPU jobs) | W4.6 |
| DS5 | DS3 + DS4 | est_s, start_s, end_s, ngpu | slowdown = mean (end_s − start_s) / est_s per run, policy and GPU count; the test must reproduce README 6.4 (1.32–1.48× vs 1.10–1.14×) before the page may show it | W4.5 |
| DS6 | `results_fair_seeds1-10/trace_seed{N}.csv`, `history_seed{N}.csv`; `lab_dual/results_dual/profile_gpu.csv`, `scaling.csv` | trace: id, arrival, user, model, batch, ngpu, iters; history: user, ngpu, runtime_s | mapping of F2 (copied rule by rule from `validate_dual.py`, lines 16–35) | W3.1, W3.2 |
| DS7 | `simulator/validation_E4.csv` | jct_err_pct, mk_err_pct | mean of absolute errors; minimum; count < 0 | W5.1 |
| DS8 | `simulator/validation_dual.csv` | seed, policy, lab_avg_jct, sim_avg_jct, jct_err_pct, makespan_err_pct, lab_head_delayed, sim_head_delayed | mean absolute errors; largest error; pairwise ranking agreement over the 6 pairs × 3 seeds | W5.2, W5.3 |
| DS9 | `simulator/results_e10.csv`, `fair_baselines.csv`, `rca_pbf.csv`, `e11_results.csv`, `e12_results_sep.csv`, `e13_results_sep.csv` | avg_jct_s and run / policy / predictor columns | as stored | W6.1, W6.2 |
| DS10 | `simulator/e14_results.csv`, `e14_stats.csv` | test_month, run, avg_jct_s; A, B, scope, mean_diff_s, ci95_lo_s, ci95_hi_s, vc_wins_A, vc_wins_B | month table; months where BestEffortFIFO < PBF | W1.3, W6.3 |
| DS11 | `website/data/reference_values.csv` | id, value, unit, source_file, source_line, note | P12 Table 3 values; 44,120 s; 15,793 s; test counts (README section 2) | WG3, W6.1, W8.1 |
| DS12 | `website/data/example_jobs.csv`, `example_history.csv` | id, arrival, ngpu, duration, user; user, ngpu, runtime_s | section 5 | W2.2, W2.6 |
| DS13 | `website/data/claims.csv` | kind (can / cannot), text, readme_section | copied from README section 8; a test checks each text is still in the README | WG9, W7.1 |

---

## 4. Facts registry (`core/facts.py`)

Each fact: `id`, `value`, `unit`, `source` (data set ID), `compute` (function), `limit` (text or none),
`label` (evidence label, WG5). Phase 1 facts:

| Fact ID | Value today | Computed from |
|---|---|---|
| FAIR_PBF_VS_BE | 10 vs 0 seeds, p = 0.002, "pbf wins" | DS2 row befifo/pbf |
| FAIR_PBF_VS_QSSF | 5 vs 5, p = 1.0, "no significant difference" | DS2 row qssf/pbf |
| FAIR_QSSF_VS_BE (not pre-registered) | 9 vs 1, p = 0.0215 | DS2 row befifo/qssf |
| FAIR_MEANS | BestEffortFIFO 42.46 / 73.33 / 96.58 / 179.49 s; QSSF 37.58 / 56.12 / 130.78 / 186.93 s; PBF 36.36 / 53.78 / 129.45 / 185.64 s | DS1 |
| LAB_PRED_ACC | 79.7 % within 2×, 17.0 % under 0.5×, n = 300 | DS3 |
| LAB_SLOWDOWN | README 6.4 values, only after DS5 test passes | DS5 |
| FIRST_RUN_MEANS | FIFO 37.40, SJF 25.48, backfill 33.40, PBF 26.17 s | DS4 |
| HELIOS_E14_BE_WINS | 4 of 4 months | DS10 |
| HELIOS_E14_DIFF | +1,506 s, interval +1,125 … +1,898, VC-months 18 vs 30 | DS10 (scope = all) |

Phase 2 and 3 facts (E4, dual validation, E10–E13, P12) follow the same pattern, from DS7–DS11.

---

## 5. Example job set (W2.6), hand-checked

`website/data/example_jobs.csv`: one server × 4 GPUs, start-up 0 s, `pred_default` 5.0 s *(our choice; unused
because every user has history)*. Each job has its own user, so its predicted runtime is one visible number
(`example_history.csv`). One prediction is wrong: C is predicted 3 s but runs 6 s.

| Job | Arrives | GPUs | True runtime | Predicted |
|---|---|---|---|---|
| A | 0 | 2 | 4 | 4 |
| B | 0 | 4 | 1 | 1 |
| C | 0 | 2 | 6 | 3 |
| D | 0 | 1 | 3 | 3 |
| E | 2 | 1 | 2 | 2 |

Schedules (start–end in s; SJF and backfill use predictions, `online=True`, as in W2.3). Each line was worked out by
hand from the rules R9–R11, R19, R29, R30 and matches `gpusim` exactly:

| Policy | A | B | C | D | E | Avg JCT | Makespan | What it teaches |
|---|---|---|---|---|---|---|---|---|
| FIFO | 0–4 | 4–5 | 5–11 | 5–8 | 5–7 | 6.60 | 11 | B blocks everyone; 2 GPUs idle 0–4 s |
| SJF | 4–8 | 0–1 | 1–7 | 1–4 | 2–4 | 4.40 | 8 | Short jobs first |
| EASY backfill | 0–4 | 6–7 | 0–6 | 7–10 | 7–9 | 6.80 | 10 | C fills the gap on its 3 s prediction, runs 6 s: B reserved for 4 s, starts at 6 s (delay 2 s) |
| QSSF | 5–9 | 4–5 | 5–11 | 0–3 | 2–4 | 6.00 | 11 | GPU-time order, no backfill: GPUs idle while B waits |
| PBF | 7–11 | 6–7 | 0–6 | 0–3 | 2–4 | 5.80 | 11 | GPU-time order + backfill; the same wrong prediction delays B by 3 s |
| BestEffortFIFO | 0–4 | 7–8 | 0–6 | 4–7 | 4–6 | 5.80 | 8 | Every job that fits starts; B, first in line, waits 7 s |

- **All six schedules are different** (no identical pair), so W2.6's "identical pair" note is not needed for this
  set. With true runtimes (the "Upper bound" switch) SJF becomes 4.40 s and backfill 5.00 s; the other four do
  not use runtimes in that switch and are unchanged.
- The numbers above are the expected values of golden test G1. They are **simulated teaching values**, never
  results of the project.

---

## 6. Design system (`design/tokens.py`, `.streamlit/config.toml`)

### 6.1 Colours (light theme, OD3). Brand hue 245° (indigo) *(our choice: no policy uses it)*

| Token | Hex | Use | Checked contrast |
|---|---|---|---|
| brand | #4338CA | buttons, links, focus ring | white text on it 7.90:1; on page 7.40:1 |
| brand_hover | #3730A3 | button hover | white text 9.93:1 |
| bg_page | #F7F7FB | page background | — |
| bg_card | #FFFFFF | cards, charts | — |
| bg_subtle | #EEEEF6 | table header, highlight block | — |
| border | #DCDCE8 | decorative card edge (not needed to identify a control) | 1.36:1 (decorative, WCAG 1.4.11 does not apply) |
| border_strong | #76768F | input borders (needed to identify a control) | 4.41:1 (≥ 3:1) |
| text_primary | #17172A | body, headings | 17.61:1 card, 16.48:1 page |
| text_secondary | #4A4A63 | captions, axis titles | 8.57:1 card |
| text_muted | #5F5F78 | small notes | 5.36:1 on bg_subtle (worst case) |
| shadow | rgba(67, 56, 202, 0.08) | card shadow, brand-tinted (D11) | — |

All neutrals have hue 240–245° (D11); pure white is hue-free.

### 6.2 Evidence labels (WG5, D13): words + icon; text colour on its tint

| Label | Icon | Text / background | Contrast |
|---|---|---|---|
| Measured on real GPUs | `:material/memory:` | #0B6B2E / #E6F4EA | 5.86:1 |
| Simulated | `:material/model_training:` | #3730A3 / #ECEBFB | 8.44:1 |
| Simulated on real trace (Helios) | `:material/dataset:` | #5B2A86 / #F1E8F8 | 8.32:1 |
| Upper bound (true runtime) | `:material/vertical_align_top:` | #7A4B00 / #FDF1DC | 6.63:1 |
| Not fair (first lab run) | `:material/warning:` | #A61B1B / #FBE7E7 | 6.33:1 |
| Validation | `:material/fact_check:` | #0F5F66 / #E3F3F4 | 6.46:1 |

### 6.3 Policy colours (D14). Fixed order = chart order

| Slot | Policy | Hex |
|---|---|---|
| 1 | FIFO | #257de0 |
| 2 | SJF | #f47230 |
| 3 | EASY backfill | #00b894 |
| 4 | QSSF | #f2a600 |
| 5 | PBF (ours) | #ee7fac |
| 6 | Kueue-style BestEffortFIFO | #008a17 |
| 7 | qssf_be (Helios only) | #6a4ce2 |

- Source: the dataviz reference palette (slots 1–7 in its validated order).
- `validate_palette.js`, light mode, surface #FFFFFF, slots 1–6, adjacent pairs: **all checks pass** (worst
  colour-blind ΔE 11.8, normal-vision ΔE 20.5).
- The three fair-rerun policies (slots 6, 4, 5), **all pairs**: pass (worst ΔE 15.6 / 20.5). These three appear
  side by side in the page-4 replay.
- **Warning from the validator:** slots 2–5 are below 3:1 against white, so every chart must carry visible
  labels or a table view (D15 already requires both).
- Upper-bound rows (true runtime) are drawn as a dashed reference line in `text_secondary`, never as a coloured bar
  (WG8).
- The validator output is saved in `design/palette_validation.txt`; a test fails if the palette in `tokens.py`
  differs from the validated one.

### 6.4 Space, shape, type

| Token | Value |
|---|---|
| space | 4, 8, 16, 24, 32, 48, 64 px (D2) |
| card padding / card gap / section gap | 24 / 24 / 48 px; page top 32 px |
| content max width | 1200 px; layout "wide" with a centred keyed container *(our choice)* |
| baseRadius / buttonRadius | 12 px / 8 px *(our choice)* |
| font / headingFont / codeFont | Streamlit built-in "sans-serif" (Source Sans) / same / "monospace" (Source Code) *(our choice: no font files to host)* |
| baseFontSize | 16 px; nothing below 14 px; weights 400 (body), 600 (labels), 700 (headings) |
| headingFontSizes | 40, 28, 22 px (h1–h3) *(our choice)* |
| numbers in tables | `st.table` with a pandas Styler: right-aligned, fixed decimals; `font-variant-numeric: tabular-nums` through a keyed class (D5, D17) |
| control height | ≥ 44 px through keyed CSS on our own buttons; Streamlit default widgets checked at [B] |

- **Font check:** whether Source Code shows a slashed or dotted zero, and whether `st.dataframe` (a canvas grid)
  uses tabular digits, is checked by eye at [B]. If not, the per-job table uses `st.table`.

### 6.5 Motion (D16, A1–A9)

- Plotly frames: one per event. On Play: 800 ms per frame, 300 ms transition, easing "cubic-in-out"
  *(our choice)*. Bars are `go.Bar` (horizontal, `base` = start), so Plotly animates them.
- No autoplay or loop. Step buttons (◀ ▶) and a slider are the main controls.
- No motion anywhere else: no page or tab transitions are added.

---

## 7. Animation design (`core/frames.py`, `core/captions.py`)

- **Input:** a list of job records `{id, arrival, start, end, gpus, ngpu, pred, reserved, head_delay}`, from
  `gpusim.Result` or from DS3 rows (`gpus` "0+1" → [0, 1]).
- **Event times:** sorted unique arrival, start and end times. Frame k shows the state at time t_k.
- **Panel 1, queue:** jobs with arrival ≤ t < start, sorted by the policy's documented key with ties by arrival,
  then input order (F8):
  - FIFO, backfill, BestEffortFIFO: arrival (R9, R11, R30);
  - SJF: pred (or true runtime in the upper-bound switch) (R10, R28);
  - QSSF, PBF: ngpu × pred (R19, R29).
  Each card shows the job id, GPU count and the sort value.
- **Panel 2, GPUs:** one row per GPU, naming the job running on it at t (or "idle").
- **Panel 3, Gantt:** bars from start to min(end, t), one row per GPU, coloured by policy colour, job id inside
  the bar; a vertical "now" line at t. The job that changed at t has a darker outline.
- **Size limit:** animation only when the run has ≤ 60 jobs (A9); otherwise a static Gantt chart.
- **Captions (A6):** built from templates filled only with record fields. Templates:
  - "t = {t} s: {job} arrives (needs {ngpu} GPU)."
  - "t = {t} s: {job} starts on GPU {gpus}."
  - "… {job} started ahead of {other}, which was ahead of it in the queue." (only when true by the panel-1 order)
  - "t = {t} s: {job} finishes."
  - "{job} was reserved for t = {reserved} s and started {head_delay} s later." (only when `reserved` is set)
  No template says why a scheduler chose something beyond these facts.
- **Compare mode (W2.4, OD5):** two figures built on the union of both runs' event times, so their sliders share one
  clock; one shared Play / step control *(our choice: one figure with two subplot rows, so a single slider drives
  both)*.

---

## 8. Page wireframes

Common frame for every page: title (h1) → one-line purpose → evidence label → content cards → limits card.
One highlight block at most per page (D12).

### Page 1: Home (phase 1)
```
[ h1  GPU Cluster Scheduling Simulator ]
[ 3-sentence problem ]                               [ button: See how schedulers decide ]
+-- HIGHLIGHT (Measured on real GPUs) ------------------------------------------+
| PBF had lower avg JCT than Kueue-style BestEffortFIFO on {FAIR_PBF_VS_BE}      |
+-------------------------------------------------------------------------------+
+-- card: Helios (Simulated on real trace) --+  +-- card: Conclusion open -------+
| BestEffortFIFO beat PBF {HELIOS_E14_...}   |  | Lab and Helios disagree: see 7 |
+--------------------------------------------+  +--------------------------------+
[ card → page 2 ]   [ card → page 4 ]   [ card → page 7 ]
```

### Page 2: How schedulers decide (phase 1)
```
[ h1 ] [ label: Simulated ]
[ example job table (DS12): job, arrives, GPUs, true runtime, predicted ]
[ tabs: FIFO | SJF | EASY backfill | QSSF | PBF | Kueue-style BestEffortFIFO | Compare ]
  tab: [ rule, 2 lines ] [ runtime info used: none / predicted / true (Upper bound switch) ]
       [ ANIMATION: queue strip / GPU rows / Gantt + now line ]
       [ ◀  ▶  Play  slider ]   [ caption for this step ]
  Compare tab: [ policy A ▼ ] [ policy B ▼ ] → two rows, one clock
[ summary table: avg JCT, avg wait, makespan per policy ] [ chart + table view ]
```

### Page 4: Lab results, real GPUs (phase 1)
```
[ h1 ] [ label: Measured on real GPUs ]
Section A: Fair rerun (10 seeds)
  [ setup card: hardware, 30 runs, 92.1 min, fairness ]
  [ verdict table: pre-registered pairs (DS2) ] [ extra results: "not pre-registered" ]
  [ 10-seed means table + bar chart (policy colours, labels on bars) ]
  [ per-seed table (expand) ]
  [ REPLAY: seed ▼  policies ☑ (≤ 3) → side-by-side animations from DS3 ]
  [ limits card: prediction accuracy {LAB_PRED_ACC}, machine slowdown, synthetic jobs, one machine ]
Section B: First run (label: Not fair)
  [ reason ] [ means table (DS4) ] — never in the same table or chart as section A (WG7)
```

### Pages 3, 5–8 (phases 2–3, wireframes refined before their build)
- **Page 3:** inputs card (policy, seed or upload, GPUs, predictor) → Run button → metrics row → animation → per-job
  table → note F4.
- **Page 5:** E4 card, dual-lab card, ranking agreement, known gap card.
- **Page 6:** P12 card, E10 → E14 step list, E14 month table + chart with upper bound as dashed line.
- **Page 7:** can / cannot claim lists (DS13), open conclusion, hypothesis "not tested".
- **Page 8:** setup, versions, tests, re-run commands, decision log, references.

---

## 9. Test plan and traceability

Folder `website/tests/`. Every test name starts with its rule ID, e.g. `test_A5_no_gpu_double_booked`. The
traceability test (T-Q3) reads both files and fails on any rule without a test.

| Rule(s) | Test file | What it asserts |
|---|---|---|
| WG1 | unit/test_scan.py | no digit in string literals of `pages/*.py` (allow-list file for none so far); loaders' values equal CSV |
| WG2 | unit/test_facts.py | every fact recomputed from its data set equals the registry value |
| WG3, F6 | unit/test_reference_values.py | each reference value's text exists at its source line; page shows "cannot be re-run" note |
| WG4 | pages/test_readonly.py | file hashes of the project (excluding `website/test_logs/`) unchanged after running all pages |
| WG5, WG6, D13 | pages/test_labels.py | each result block has one label (words + icon) and its limit text |
| WG7 | unit/test_no_merge.py | no table / figure data frame mixes DS1–DS3 with DS4 |
| WG8 | unit/test_figures.py | upper-bound rows only as reference lines; not in rankings |
| WG9 | unit/test_scan.py | no banned phrase (`data/banned_phrases.txt`, e.g. "Kueue " without "-style") in page text |
| W1.x, W2.1, W2.3, W2.5, W4.x, D12, D18 | pages/test_p1.py, test_p2.py, test_p4.py | AppTest: page runs without error, shows the required elements, at most one highlight |
| W2.2, W2.6 (G1) | golden/test_example.py | the six schedules equal section 5 (hand-derived) and a direct `gpusim` call |
| W2.4 | unit/test_frames.py | compare mode: both runs on one shared clock |
| W3.2 (G2) | golden/test_lab_trace.py | mapping reproduces the 12 rows of `validation_dual.csv` (avg JCT and makespan, 2 decimals) |
| W3.3, W3.4, W3.5 | unit/test_upload.py, test_runner.py | good / bad files; > 5 s refused; outputs present |
| A2, A4, A5 | unit/test_frames.py | bars equal records; frames in time order at every event; no double-booked GPU, gang start, no start before arrival, for the example and all 30 fair-rerun files |
| A3 / F8 | unit/test_frames.py | for FIFO, SJF and QSSF runs, every job that starts is the head of the displayed queue; for backfill, PBF and BestEffortFIFO, a job that starts while not at the head gets the "started ahead of" caption |
| A6 | unit/test_captions.py | every job id and time in a caption exists in the records; only the templates of section 7 are used |
| A7, A8, A9 | unit/test_figures.py + [B] | no autoplay / loop settings; step controls present; > 60 jobs → static figure; frame rate [B] |
| D1, D17 | unit/test_scan.py | no hex colour or px value outside `design/`; no selector on internal class names or `data-testid` |
| D2, D6, D11, D14 | unit/test_tokens.py | spacing on the scale; every listed contrast pair ≥ its threshold; neutral hues 240–245°; palette equals the validated palette |
| D15, D16 | unit/test_figures.py | one y-axis; legend when ≥ 2 series; table view present; transition ≤ 300 ms |
| D3–D5, D7–D10 | browser/ (Playwright, OD2) or Q9 checklist | computed styles at 1440 / 1024 / 768 / 390 px: no sideways scroll, controls ≥ 44 px, text ≥ 14 px, focus ring visible, buttons one line |
| Q3 | unit/test_traceability.py | every rule ID in REQUIREMENTS_WEB.md appears in at least one test name |
| Q4 | command in section 10 | existing suites: 83 / 69 / 52 / 63 pass |

---

## 10. Build plan (phase 1 = pages 1, 2, 4)

Each step: write its tests → run them red and save the log (`test_logs/`) → write the code → run green → save the
log.

1. Skeleton: `app.py`, `config.toml`, `design/tokens.py`, `core/paths.py`; tests D1, D2, D6, D11, D14, D17, Q3.
2. Data: `core/loaders.py`, `core/facts.py`, `data/reference_values.csv`, `data/claims.csv`; tests WG1–WG3, WG9.
3. Simulation: `core/sim_runner.py`, `core/lab_trace.py`; golden tests G1, G2.
4. Animation: `core/frames.py`, `core/captions.py`, `core/figures.py`; tests A2–A9, D15, D16, W2.4.
5. Pages 1, 2, 4 and `ui/components.py`; AppTest page tests; WG4–WG8.
6. Verify: all tests green, existing suites (Q4), Q9 checklist with screenshots, blind tests (Q6), review (Q7).

Existing suites (Q4), from `PGC_COURSE_PROJECT/`:
```
cd simulator && python -m pytest -q tests && python -m pytest -q tests_blind
cd ../lab_dual && python -m pytest -q && python -m pytest -q tests_blind
```

---

## 12. v2: React + FastAPI (2026-12-17)

Implements REQUIREMENTS_WEB v2 (A1, D1, D17, D18, Q5, Q6, Q8, S1–S6). Sections 1, 3–7 stay valid. Section 2
(architecture), the `config.toml` parts of 6 and the page-test rows of 9 are replaced by this section. Reason for
the change: `CURRENT_STATUS.md` section 4.

### 12.1 Architecture

```
website/
  core/ design/ data/      unchanged (Python, tested); tokens.py gains css_vars() (D1)
  api/                     FastAPI, Python
    blocks.py              label, limits, card, table, animation as plain dicts (was ui/components.py)
    views.py               one function per page / control, all sentences live here (was pages/*.py)
    main.py                GET routes (12.2), serves web/dist and index.html for page URLs (S4)
    fixtures.py            saves each endpoint's JSON to web/src/fixtures/ (S3)
  web/                     React + TypeScript, built with Vite
    index.html  package.json  package-lock.json  vite.config.ts  tsconfig.json
    src/
      main.tsx             router, fonts, CSS
      api.ts               useApi(url): fetch + loading / error state
      tokens.css           GENERATED from design/tokens.py; never edited by hand (D1)
      styles.css           all styling, var(--token) values only (D17)
      icons.tsx            evidence label id -> icon
      components.tsx       Label, Limits, Card, Table, Chart, Animation
      pages/               Home.tsx  Schedulers.tsx  Lab.tsx
      types.ts             API shapes of 12.2
      fixtures/            API JSON for component tests (S3)
      *.test.tsx           Vitest component tests
  tests/api_tests/               API tests (pytest + TestClient)
```

- **Data flow:** CSV → `core/` → `api/views.py` (sentences, tables, figures as JSON) → React components.
  React computes nothing and holds no sentence (S2).
- **Run:** `cd web && npm install && npm run build` (once), then from `website/`:
  `python -m uvicorn api.main:app --port 8000`. Development: `npm run dev` (Vite proxies `/api` to port 8000).
- **Caching:** `functools.lru_cache` on view functions *(our choice: the data files never change at run time)*.

### 12.2 API contract (S3)

Shared shapes:

| Shape | Fields |
|---|---|
| Para | `lead` (bold start or null), `text` |
| Label | `id` (key of `tokens.LABELS`), `words` |
| Table | `key`, `columns` [{`name`, `numeric`, `code`}], `rows` [[str]] (numbers formatted in Python: 2 decimals, `fmt` attrs) |
| Card | `key`, `kind` (card / highlight / note), `title`, `label` (Label or null), `body` [Para], `tables` [Table], `chart` (Plotly JSON or null), `limits` (str or null) |
| Animation | `key`, `figure` (Plotly JSON with frames, slider, Play / Pause), `times` [str] (frame names), `heads` [str] ("t = … s"), `captions` [[str]] (one list per time; policy name in front when there are several runs), `tables` [{`title`, `table`}] (table view) |

| Endpoint | Returns | Was |
|---|---|---|
| `GET /api/home` | `doc_title`, `title`, `problem` (Para), `link`, `cards` [highlight fair, card helios, note conclusion], `nav` [{`to` or null, `title`, `text`}] | pages/home.py |
| `GET /api/schedulers?upper=0/1` | `doc_title`, `title`, `example` (Card), `toggle`, `tabs` [{`id`, `name`, `rule`, `notes` [str], `runtime`, `label`, `animation`}], `compare` {`policies` [{`id`, `name`}], `a`, `b`, `first`, `second`, `runtime`, `label`}, `cards` [summary, upper bound only if upper=1] | pages/schedulers.py |
| `GET /api/compare?a=&b=` | Animation (example, predicted runtime) | Compare tab |
| `GET /api/lab` | `doc_title`, `title`, `intro`, `cards` [fair_setup … fair_limits], `replay` {`seeds`, `policies`, `default`, `max`, `seed_label`, `policy_label`, `empty`}, `first` (Card, kind card, label not_fair) | pages/lab.py |
| `GET /api/replay?seed=&policies=a,b` | Animation (measured, 1–3 policies); 422 for an unknown seed / policy, none, or more than 3 | Replay card |
| `GET /`, `/schedulers`, `/lab` | `web/dist/index.html` (S4) | `st.navigation` |

Card keys and their order stay those of the Streamlit pages, so every page test ports one to one.

### 12.3 Component map (Streamlit → React)

| Streamlit (v1) | React (v2) | Notes |
|---|---|---|
| `ui.label` (keyed container) | `<Label>`: icon + words, colours from `.label-<id>` | D13, WG5 |
| `ui.limits` (`st.caption`) | `<Limits>`: info icon + "Limits: …" | WG6 |
| `ui.card` / `ui.highlight` | `<Card>`: `<section class="card / highlight / note">` | D2, D12 |
| `ui.table` (pandas Styler) | `<Table>`: `<table>`, `.num` right-aligned, `.code` in code font, tabular digits | D3, D5 |
| `st.plotly_chart` | `<Chart>`: `Plotly.react` on a div; toolbar off | A1, D7 |
| `ui.animation` + session state | `<Animation>`: Previous / Next call `Plotly.animate` on the named frame; slider and Play update the step through Plotly events; caption = `captions[step]` | A1, A7 |
| `st.tabs` | `role="tablist"` buttons, arrow keys move between tabs | W2.1, D7, D8 |
| `st.toggle`, `st.selectbox`, `st.multiselect` | native `<input type="checkbox">`, `<select>`, checkboxes (at most 3 ticked) | D7, W4.3 |
| `st.navigation` / `st.page_link` | react-router `<Routes>` / `<Link>` | S4 |
| `st.set_page_config` | `document.title = doc_title`; one favicon in `index.html` | D18 |

### 12.4 Choices *(our choice unless stated)*

- **TypeScript** (team lead, 2026-12-17): the API shapes of 12.2 are typed once in `web/src/types.ts`; `tsc` checks
  every component against them at build time, and S3 fixture tests check the live API against the fixtures.
- **plotly.js-dist-min used directly**, no React wrapper package: about 20 lines in `<Chart>`.
- **Fonts:** `@fontsource/source-sans-3` and `@fontsource/source-code-pro`, bundled (S5). `FONT` in `tokens.py`
  becomes `"Source Sans 3"`. Code font with `font-feature-settings: "zero"` for a slashed zero (D5).
- **Icons:** `lucide-react` (bundled, one icon per label). The `:material/…` names in `tokens.LABELS` stay for
  the Streamlit files until they are removed.
- **Numbers formatted in Python**, so React never rounds or computes (S2, WG1).
- **Streamlit files** (`app.py`, `pages/`, `ui/`, `tests/pages/`, `tests_blind/test_blind_web.py`) stay until v2
  passes M4; removing them needs the team lead's approval.

### 12.5 Tests (rule → test)

| Rule(s) | Test | Asserts |
|---|---|---|
| W1.x, W2.1, W2.3–W2.5, W4.1–W4.6, WG3, WG5–WG8, D12 | `tests/api_tests/test_api.py` | the 24 page tests of `tests/pages/` ported to the JSON, same assertions |
| W2.4, W4.3 | `tests/api_tests/test_api.py` | compare and replay: runs, shared clock, 1–3 policies, 422 cases |
| WG4, S1 | `tests/api_tests/test_api.py` | only GET routes; file hashes unchanged after calling every endpoint |
| S3 | `tests/api_tests/test_api.py` | each fixture in `web/src/fixtures/` equals the live response |
| S4 | `tests/api_tests/test_api.py` + [B] | page URLs return `index.html`; [B] each page loaded directly, styles measured |
| D1 | `tests/unit/test_tokens.py` | `web/src/tokens.css` equals `tokens.css_vars()` |
| D1, D17, S2, S5, S6, WG1, WG9 | `tests/unit/test_scan.py` | scans extended to `api/` and `web/src/` |
| A1, A7, D13, D18, WG6, D3, D5 (classes) | `web/src/*.test.tsx` (Vitest, jsdom, Plotly mocked) | step buttons call animate with the right frame, disabled at the ends, caption follows the step, no autoplay; label = words + icon; limits inside the card; numeric cells right-aligned; title set |
| Q3 | `tests/unit/test_traceability.py` | rule IDs now include S1–S6; Vitest test names count |
| D2–D10, A7, A8 [B] | `test_logs/browser_check.py` (port 8599, uvicorn) | as before, plus each page opened directly (S4) |

### 12.6 Build plan (checkpoints, each: tests red → code → green → logs → review)

| Step | Content | Logs |
|---|---|---|
| M1 | `api/` + `tests/api_tests/` + scan / traceability updates; fixtures saved | `test_logs/m1_red.txt`, `m1_green.txt` |
| M2 | `web/` skeleton, `tokens.css` export, `styles.css`, `components.tsx` + component tests | `m2_red.txt`, `m2_green.txt` |
| M3 | three pages, router, build served by uvicorn (S4), page component tests | `m3_red.txt`, `m3_green.txt`, `m3_smoke.txt` |
| M4 | verify: all suites (Q4), browser check + Q9 checklist, blind v2 (Q6), review request (Q7), README (Q10) | `m4_*.txt`, `screens/` |

---

## 13. v3: interactive simulator (2026-12-17)

- **Endpoint.** `POST /api/simulate` body `{servers, gpus_per_server, policy, jobs:[{id, user, arrival, ngpu, duration}]}`.
  Validation by a pydantic model (V8). Runs `sim_runner.run_custom` = `gpusim.simulate(jobs, servers,
  gpus_per_server, policy, history=example_history, online=True, startup_s=0, pred_default=EXAMPLE default)` in a
  worker thread with a 5 s limit (503 on timeout). Response: `{n_gpus, records:[{id, user, arrival, start, end,
  ngpu, gpus, pred, dur, wait, jct}], rejected:[{id, reason}], means:{jct, wait}}` (numbers raw; the browser formats
  them with one shared function). `GET /api/setup` gives the six policies (id, name, rule), limits, example jobs.
- **Why re-run works (V6).** The simulator decides at each time from jobs that have arrived; a job arriving at t
  cannot change decisions before t. V6 tests this on random job sets for all six policies.
- **Browser.** State = setup + job list + clock. Add job: append `{arrival: clock}`, POST, keep the clock. The view
  at time t is computed from the records (running: start <= t < end; queue: arrival <= t < start, in arrival
  order; finished: end <= t). Queue order shown is arrival order, not the policy's pick order (V5: no rule in web).
  Step jumps to the next start/end/arrival time.
- **Pages.** `/` Simulator, `/results` Results (home + lab views). `/schedulers`, `/lab` removed from the router.
- **Checkpoints.** C2 endpoint + V tests; C3 web foundation; C4 Simulator page; C5 Results page + one command;
  C6 verify (suites, browser check, checklist, review request, README).

## 11. Change log
- 2026-12-17: section 12 added (v2, React + FastAPI, team lead decision); replaces section 2 and the
  Streamlit parts of sections 6 and 9.
- 2026-12-17: F9, F10 added during build step 4 (found by test T-A3 on the measured files).
- 2026-12-17: v1 draft written for approval. Example data files written (`data/example_jobs.csv`,
  `data/example_history.csv`).
- 2026-12-17: section 13 (v3 interactive simulator) added, approved by the team lead.
