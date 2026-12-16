# Project 23 Website: Requirements (v2)

**Status:** v3, **approved by the team lead on 2026-12-17** (interactive simulator, section 5b). v2 approved 2026-12-17 (stack change, see below). v1 approved 2026-12-16 with defaults OD1–OD5.
Written **before** the code (README rule 4). Every rule has an ID. Each rule names how it is checked. Tests are
written from these rules and must fail before the code that satisfies them exists.

Scope approved by the team lead (2026-12-16): the 8-page plan, Plotly animations, build order
(phase 1 = pages 1, 2, 4; phase 2 = pages 6, 7; phase 3 = pages 3, 5, 8).

**v2 (2026-12-17, team lead decision):** the user interface moves from Streamlit to **React + FastAPI**, because
Streamlit did not give enough control over the design rules (`website/CURRENT_STATUS.md`, bugs B1–B3). All content,
data, animation and design rules stay the same. Changed rules: A1, D1, D17, D18, Q5, Q6, Q8, OD4; new rules: section
5a (S1–S6). In every *Check*, "page test" now means an API test (content, pytest + FastAPI `TestClient`) and, where
the rule is about the screen, a component test (Vitest).

---

## 0. Open decisions (team lead)

Until a decision is made, the default below applies and is marked "our choice".

| # | Question | Default until decided |
|---|---|---|
| OD1 | Own design system (colours, fonts), or one written by the agent? | Agent writes `website/design/tokens` in the design phase; team lead approves it |
| OD2 | Install Playwright (browser tests, a few hundred MB download)? | Not installed. Rules marked **[B]** are checked by hand with the checklist in Q9 until approved |
| OD3 | Light theme only, or light and dark? | Light only |
| OD4 | Hosting: local only, or public online (team names become public)? | Local only (one command, S4) |
| OD5 | Compare mode (two policies side by side) in phase 1? | Yes, in phase 1 (part of page 2 in the approved plan) |

---

## 1. Purpose and limits

- **WP1 Purpose.** The website presents Project 23 (problem, policies, evidence, limits) to faculty and reviewers,
  and lets them run the project's own simulator on small job lists.
- **WP2 No new results.** The website creates no new experimental result. It shows results already in the
  repository and runs `simulator/gpusim` on small inputs, labelled "Simulated".
- **WP3 Non-goals.** No Kubernetes, no real GPU execution, no user accounts, no database, no live Helios runs
  (one Helios month takes 60–300 s, `task_s` in `simulator/e12_results_sep.csv`), no changes to experiment files.

---

## 2. Data integrity (most important)

- **WG1 Numbers from files only.** Every number on every page is read at run time from a repository file named in
  this document. No result number is typed into page code. *Check:* unit tests compare each displayed value with
  the value computed from its source file; a code scan test fails on numeric literals in page text.
- **WG2 Facts registry.** Numbers in sentences (for example "79.7 % within 2×") come from one registry module.
  Each entry holds: value, source file, how it is computed, and a limit note if any. *Check:* a test recomputes
  every registry entry from its source file and compares.
- **WG3 Numbers that cannot be re-run.** Values whose script was not saved (44,120 s ageing test; 15,793 s isolation
  test, README 6.3) are shown only with the note "script not saved; cannot be re-run", source
  `simulator/RESULTS_v3.md`. *Check:* page test looks for the note next to the value.
- **WG4 Read-only.** The website never writes, moves or deletes any file outside `website/`. *Check:* test runs every
  page and compares file hashes of the project folders before and after.
- **WG5 Evidence labels.** Every result block carries exactly one label, in words plus an icon:
  "Measured on real GPUs", "Simulated", "Simulated on real trace (Helios)", "Upper bound (true runtime)",
  "Not fair (first lab run)", "Validation". *Check:* page tests.
- **WG6 Limits beside results.** Each result block shows its limits from README sections 6 and 8 next to it, not
  only on page 7. *Check:* page tests look for the limit text in the same block.
- **WG7 No merged lab runs.** Numbers from the first lab run (`lab_dual/results_dual/`) and the fair rerun
  (`results_fair_seeds1-10/`, `lab_dual/results_fair/`) are never placed in one table, chart or ranking (README 6.4,
  machine slowdown). *Check:* test inspects every table and chart data frame for mixed sources.
- **WG8 No exact runtime as a competitor.** Rows that used the true or profiled runtime are labelled "Upper bound"
  or "Not fair" and are never ranked against prediction-based policies (README 6.5). *Check:* page tests.
- **WG9 Wording rules.** The site uses "Kueue-style BestEffortFIFO", never "Kueue" alone (R30); it shows the
  README 8 "cannot claim" list and makes none of those claims. *Check:* text scan test for banned phrases.

---

## 3. Pages (content)

### Page 1: Home (phase 1)
- **W1.1** States the problem in at most 3 sentences (shared GPUs, waiting jobs, gang rule).
- **W1.2** One highlighted result: PBF vs BestEffortFIFO, lower avg JCT on 10 of 10 seeds, sign test p = 0.002
  (`lab_dual/results_fair/fair_pairs.csv`), labelled "Measured on real GPUs".
- **W1.3** States the Helios result next to it (BestEffortFIFO beat PBF in 4 of 4 test months,
  `simulator/e14_results.csv`, `e14_stats.csv`) and that the conclusion is open.
- **W1.4** Links to pages 2, 4 and 7 as cards.

### Page 2: How schedulers decide (phase 1)
- **W2.1** One tab per policy: FIFO, SJF, EASY backfill, QSSF, PBF, Kueue-style BestEffortFIFO. Each tab gives the
  rule in at most 2 lines, taken from README section 4.
- **W2.2** Each tab shows the animation (section 4) of one fixed example job set run through `gpusim`.
- **W2.3** Each tab states what runtime information the policy uses: none (FIFO, BestEffortFIFO), predicted
  (QSSF, PBF; and SJF / backfill by default, `online=True`), or true runtime (SJF / backfill only when the user
  switches to it, labelled "Upper bound").
- **W2.4 Compare mode.** Two policies chosen by the user play side by side on the same clock and the same jobs.
- **W2.5** A summary table at the end: avg JCT, avg wait, makespan per policy for the example, labelled "Simulated".
- **W2.6 Example job set.** Stored in `website/data/example_jobs.csv` (and its history file if predictions need
  one), chosen in the design phase: 1 server × 4 GPUs, at least one multi-GPU job, at least one moment where the
  first job is blocked. A golden test records which policy pairs give identical schedules; for each identical pair
  the page says so in words.

### Page 3: Playground (phase 3)
- **W3.1 Inputs.** Policy (the six above); job list = fair-rerun seed 1–10 (`results_fair_seeds1-10/trace_seed*.csv`
  with `history_seed*.csv`) or an uploaded CSV; GPU count; predictor (R18 or true runtime, the latter labelled
  "Upper bound").
- **W3.2 Trace mapping.** Lab trace columns are turned into `gpusim.Job` fields exactly as
  `simulator/validate_dual.py` does it (to be confirmed and written down in the design phase). *Check:* golden test,
  website run = direct `gpusim.simulate` call with the same arguments.
- **W3.3 Upload checks.** Required columns, numeric types, GPU count ≥ 1 and ≤ cluster size, arrival ≥ 0,
  duration > 0, at most 500 jobs and 1 MB. Bad files are refused with a message saying what is wrong. *Check:* unit
  tests with good and bad files.
- **W3.4 Time limit.** A run that would take more than 5 s is refused with a message. *Check:* unit test.
- **W3.5 Outputs.** Animation (section 4), metrics (avg JCT, avg wait, makespan, utilisation), one table row per
  job, PBF / backfill reservations and head delays (`Rec.reserved`, `Rec.head_delay`). Labelled "Simulated".

### Page 4: Lab results, real GPUs (phase 1)
- **W4.1 Fair rerun first.** Per-seed table and 10-seed means (avg JCT, 2-GPU wait, max wait, makespan) from
  `lab_dual/results_fair/fair_summary.csv`; pre-registered verdicts from `fair_pairs.csv` with the rule (R27: lower
  on ≥ 9 of 10 seeds).
- **W4.2** Extra results marked "not pre-registered" (README D20).
- **W4.3 Measured replay.** The animation replays one real run from `results_fair_seeds1-10/sched_<policy>_seed<N>.csv`
  (`start_s`, `end_s`, `gpus`); user picks seed and up to 3 policies side by side.
- **W4.4** Prediction accuracy (79.7 % within 2×, 17.0 % under 0.5×) computed from `pred_s` and `end_s − start_s`
  in `sched_pbf_r18_seed*.csv`.
- **W4.5** Machine-slowdown note (README 6.4) shown in the same block.
- **W4.6 First run.** A separate section for `lab_dual/results_dual/`, labelled "Not fair (first lab run)" with
  the reason (SJF and backfill had profiled runtimes).

### Page 5: Simulator vs real lab (phase 3)
- **W5.1** E4 errors from `simulator/validation_E4.csv` (avg JCT 13.5 %, makespan 3.9 %, worst −43.5 %).
- **W5.2** Dual-lab errors and ranking agreement (6.4 %, 2.4 %, 18/18 pairs) from `simulator/validation_dual.csv`.
- **W5.3** Known gap shown: head-delayed jobs under backfill, lab 20/24/16 vs simulator 0.

### Page 6: Helios results (phase 2)
- **W6.1** P12 reproduction (SJF +2 %, FIFO +13.8 %, cause not found).
- **W6.2** E10 → E14 story in order, each step with its file (`results_e10.csv`, `fair_baselines.csv`,
  `rca_pbf.csv`, `e11_results.csv`, `e12_results_sep.csv`, `e13_results_sep.csv`, `e14_results.csv`, `e14_stats.csv`).
- **W6.3** Static charts only (no animation, WP3). E14 table per month and the decision rule (D12).
- **W6.4** Comparisons with P12's QSSF labelled "not like-for-like".

### Page 7: Findings and limits (phase 2)
- **W7.1** The README 8 "can claim" and "cannot claim" lists.
- **W7.2** The lab vs Helios disagreement and the prediction-accuracy hypothesis, marked "not tested".
- **W7.3** States that the project conclusion is open (team lead, D18).

### Page 8: Method and reproducibility (phase 3)
- **W8.1** Hardware, software versions, test counts (README 2), how to re-run (README 10), decision log D1–D20.
- **W8.2** References (papers and industry sources used).

---

## 4. Animation

- **A1 Method.** Plotly figures with frames, a Play / Pause button and a slider, built in Python (`core/figures.py`)
  and drawn in the browser by plotly.js. Step back / forward run in the browser (no server call per step). No
  server-side redraw loops. *Check:* unit test on the figure; component test on the step buttons.
- **A2 Source.** Frames are built only from `gpusim.Result` records (simulated) or from `sched_*.csv` rows
  (measured). *Check:* unit test, every bar in every frame equals the record's start, end and GPUs.
- **A3 Panels.** Each animation shows: (1) the waiting queue in the order the policy uses, (2) the GPUs with the
  job running on each, (3) a Gantt chart growing with the clock.
- **A4 Frame times.** One frame at every event (arrival, start, finish), in time order. *Check:* unit test.
- **A5 Physical rules in every frame.** No GPU holds two jobs (slots = 1); a multi-GPU job appears on all its GPUs
  in the same frame; no job starts before it arrives. *Check:* unit test over all frames of all example and lab
  runs.
- **A6 Captions state facts only.** Each frame caption is built from record fields (time, job, GPUs, arrival order,
  reservation, head delay), for example "t = 5 s: B starts on GPU 3; B arrived after C". No caption gives a reason
  the records do not contain. The policy rule is shown separately as fixed text. *Check:* unit test, every job id
  and time in a caption exists in the records.
- **A7 Controls.** Step back / step forward work without Play; Play is optional; no autoplay, no loop.
  *Check:* page test **[B]**.
- **A8 Smoothness.** During Play the browser renders at ≥ 24 frames per second on the team lead's laptop.
  *Check:* **[B]** browser frame-rate measurement.
- **A9 Size limit.** Animation is offered only for runs with at most 60 jobs; larger runs show a static Gantt chart.
  *(our choice: lab runs have 30 jobs)*

---

## 5. Design

Sources: Emil Kowalski (emilkowal.ski), UI UX Pro Max (GitHub nextlevelbuilder/ui-ux-pro-max-skill), Material
Design spacing, Apple design tips, WCAG 2.2, the team lead's rule list (2026-12-16).

- **D1 One design system.** All colours, spacing, radii and font sizes come from one tokens file
  (`website/design/tokens.py`). The browser gets them as CSS variables in `web/src/tokens.css`, generated from
  that file. *Check:* code scan test, no colour hex or px value outside `design/` and the generated file; a test
  fails if the generated file differs from `tokens.py`.
- **D2 Spacing scale.** Only 4, 8, 16, 24, 32, 48, 64 px. Card padding 24 px; gap between cards 24 px; gap between
  sections 48–64 px. *Check:* unit test on tokens; **[B]** computed-style test.
- **D3 Layout.** One left edge per page; content max width 1200 px *(our choice)*; text left-aligned, numbers
  right-aligned in tables. *Check:* **[B]**.
- **D4 Text size.** Body 16 px, nothing below 14 px, no font weight below 400; line length ≤ 75 characters for
  paragraphs. *Check:* **[B]** computed-style test.
- **D5 Numbers and codes.** Tables use equal-width digits; job ids, seeds and code use a font with a slashed or
  dotted zero (font chosen in design). *Check:* **[B]**.
- **D6 Contrast.** Text ≥ 4.5:1 against its background; large text and UI parts ≥ 3:1 (WCAG 2.2). *Check:* unit test
  on every token pair.
- **D7 Target size.** Buttons and controls ≥ 44 px tall (Apple); never below 24 × 24 px (WCAG 2.5.8). *Check:* **[B]**.
- **D8 Focus ring.** Keyboard focus is always visible; never removed (WCAG 2.4.7). *Check:* **[B]** Tab-key test.
- **D9 No sideways scroll.** At widths 1440, 1024, 768 and 390 px the page does not scroll sideways. Wide charts or
  tables scroll inside their own box only. *Check:* **[B]**.
- **D10 Buttons on one line.** Button labels never wrap at the four widths. *Check:* **[B]**.
- **D11 One hue for neutrals.** Greys, borders and backgrounds are tints of the brand hue; card shadows use that
  hue, not pure black. Policy colours are the only exception. *Check:* unit test on tokens.
- **D12 One highlight per page.** At most one highlighted takeaway block per page. *Check:* page test.
- **D13 Urgency in words.** Warnings and labels are words plus an icon, never colour alone. *Check:* page test.
- **D14 Policy colours.** Each policy has one fixed colour on every page and chart; the six colours pass the
  colour-blindness check of the dataviz validator (`validate_palette.js`). *Check:* unit test.
- **D15 Charts.** One y-axis per chart; a legend when there are ≥ 2 series; a table view for every chart; thin
  marks. *Check:* unit test on figure objects.
- **D16 Motion.** Animation only where it explains (A1–A9). No animation on page change, tab change or policy
  switch. Transitions ≤ 300 ms with easing *(our choice)*. *Check:* unit test on figure settings.
- **D17 Styling method.** One plain CSS file (`web/src/styles.css`) on our own class names, using only `var(--…)`
  token values; no inline style values in components; no selectors on third-party class names (Plotly's own
  controls are styled through the figure in Python). *Check:* code scan test.
- **D18 Page title and icon.** Every page sets its own browser title; the site has one icon. Link-preview meta
  tags only if OD4 = public. *Check:* component test.

---

## 5a. Web stack (v2)

- **S1 Stateless API (v3).** FastAPI offers GET endpoints plus one POST, `/api/simulate` (V5); no endpoint stores
  state or writes a file (WG4). *Check:* API test.
- **S2 Text and numbers from the API.** Every sentence and number on screen comes from an API response built
  from `core/` (WG1, WG2). React files hold layout only: no string literal or JSX text with a digit.
  *Check:* code scan test on `api/` and `web/src/`.
- **S3 One contract.** Each endpoint's response shape is fixed in DESIGN_WEB section 12. Component tests use JSON
  fixtures saved from the real API; a test fails if a fixture differs from the live response. *Check:* API test.
- **S4 One command, every URL.** After one build (`npm run build`), `uvicorn api.main:app` serves the site and the
  API on one port. Opening any page URL directly (link, bookmark, reload) shows the full page with its styles.
  *Check:* API test (each page URL returns the page); **[B]** each page loaded directly, styles measured.
- **S5 No outside requests.** Fonts and icons are bundled; the site makes no request outside its own server.
  *Check:* code scan test (no `http://` or `https://` in `web/src/` or `web/index.html`).
- **S6 Small client.** No state library, no CSS framework, no component library *(our choice: fewer parts)*.
  Allowed runtime packages: react, react-dom, react-router-dom, plotly.js (minified build), the two font packages,
  an icon package. Build and test tools (Vite, TypeScript, Vitest, Testing Library, jsdom) are dev packages only. *Check:* test on `web/package.json` dependencies.

## 5b. Interactive simulator (v3)

The team lead rejected the v2 three-page plan on 2026-12-17: a simulator must let the user push jobs. v3 has two
pages: **Simulator** (`/`, main page) and **Results** (`/results`, the measured evidence of the old Home and Lab
pages). The v2 Schedulers page (per-policy animations, W2.x) is dropped; its tests stay until the Streamlit files go.

- **V1 Setup.** The user picks servers (1-4), GPUs per server (1-8) and one of the six policies; the policy's rule
  is shown from `core/policies.py` (README section 4). *Check:* API test (setup options and rule text come from the API).
- **V2 Push jobs.** A form (user, GPUs, run time) with an **Add job** button; the job arrives at the current clock
  time. A **Load example jobs** button loads `data/example_jobs.csv`. *Check:* component test.
- **V3 Controls.** Play, Pause, Step (next event) and Reset run in the browser on the returned schedule.
  *Check:* component test.
- **V4 View.** One box per GPU, the waiting queue, running, finished (wait, JCT) and rejected jobs; each job shows
  predicted and true run time (simulator rule R18: user's last 5 same-size jobs, else all same-size jobs, else all
  jobs, else the default; history starts from `data/example_history.csv`);
  average JCT and average wait. *Check:* API test (fields), component test (render).
- **V5 Real simulator only.** The browser sends the job list; `POST /api/simulate` runs `gpusim.simulate` through
  `core/sim_runner.py` and returns the schedule. No scheduling rule is written in `api/` or `web/`.
  *Check:* API test (V7), code review.
- **V6 Past is fixed.** Adding a job that arrives at time t does not change the start or end of any job that
  started before t. If this fails, Add job cannot work by re-running, and the build stops. *Check:* API test over
  all six policies and many job sets.
- **V7 Same as direct run.** The API schedule equals a direct `gpusim.simulate` call on the same input.
  *Check:* API test.
- **V8 Input limits.** At most 50 jobs; servers 1-4; GPUs per server 1-8; job GPUs 1-32; run time > 0 and at most
  3600 s; arrival >= 0; user at most 20 characters; a run longer than 5 s is stopped. Bad input returns 422 with the
  reason. *Check:* API test.
- **V9 Results page.** Shows the measured results (fair lab, Helios, verdicts, limits, open conclusion) from the
  existing API views; every number traceable (section 2). *Check:* API test.

---

## 6. Quality and process (SDLC + TDD)

- **Q1 Phases.** Requirements (this file, approved) → design (`website/DESIGN_WEB.md`: data contracts, page
  wireframes, tokens, example job set, traceability matrix rule → test) → tests first → build → verify → deploy
  (local) → maintain. Each phase ends only when its exit check passes (Q10).
- **Q2 Tests first.** For each rule, its test is written and run **red** (failing) before the code; the red run is
  saved to `website/test_logs/`. *Check:* log files exist for each phase.
- **Q3 Traceability.** Every rule ID in this file maps to at least one test; every test names its rule ID.
  *Check:* a test parses this file and the test files and fails on any unmapped ID.
- **Q4 Simulator untouched.** The website imports `simulator/gpusim` as it is. If a change is ever needed, it gets a
  new rule in `simulator/REQUIREMENTS.md` and tests first. *Check:* existing suites still pass: `simulator/tests`
  83, `simulator/tests_blind` 69, `lab_dual/tests` 52, `lab_dual/tests_blind` 63.
- **Q5 Test types.** Unit (pytest), API (pytest + FastAPI `TestClient`), component (Vitest + Testing Library,
  on API fixtures, S3), browser **[B]** (Playwright, OD2), golden (website output = direct `gpusim` call).
- **Q6 Blind tests.** An independent agent writes tests from this file only (as `simulator/tests_blind/`); its
  questions go to `website/AMBIGUITIES_WEB.md`. v2: a new blind round against the API (`tests_blind/v2/`).
- **Q7 Review.** Anti-Gravity reviews the requirements, design and finished site through `CLAUDE_ANTI-GRAVITY/`.
- **Q8 Versions.** `website/requirements.txt` pins fastapi, uvicorn, plotly 6.7.0, pandas and the test tools;
  `web/package.json` pins exact versions and `web/package-lock.json` is kept.
- **Q9 Manual checklist.** Until OD2 is decided, every **[B]** rule is checked by hand at the four widths, with
  screenshots saved in `website/test_logs/screens/`.
- **Q10 Done means.** All tests green, blind tests green, Q9 checklist complete, review findings closed or
  recorded, README updated (folder map and change log).

---

## 7. Change log
- 2026-12-16: v1 draft written for approval.
- 2026-12-16: approved by the team lead (defaults OD1–OD5 apply).
- 2026-12-17: v2, stack moved to React + FastAPI (team lead decision). Changed A1, D1, D17, D18, Q5, Q6, Q8, OD4;
  added S1–S6. Reason: `CURRENT_STATUS.md` section 4 (B1–B3).
- 2026-12-17 v3: interactive simulator (section 5b, V1-V9); S1 allows one stateless POST; Schedulers page dropped. Approved by the team lead.
