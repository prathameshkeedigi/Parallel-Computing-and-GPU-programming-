# Project 23 Website: Requirements (v4, 4 pages)

Status: draft, 2026-12-17, waiting for the team lead's approval.
Replaces the page plan in `REQUIREMENTS_WEB.md` (v3). That file is kept unchanged for its tests and history.
Visual design: chosen with the UI UX Pro Max skill. There is no separate design document.

## 1. Purpose

The site shows how GPU cluster schedulers decide, lets a visitor run our real simulator, shows our measured results, and compares our work with industry tools.

## 2. Pages

| ID | Page | Path | What the visitor can do | Data source |
|---|---|---|---|---|
| P1 | How each policy works | `/` | Watch one small job set scheduled by each policy (FIFO, SJF, EASY backfill, QSSF, PBF, Kueue-style BestEffortFIFO): play, pause, step, and compare two policies side by side. Each policy has a one-line rule. | `GET /api/schedulers`, `GET /api/compare` (real simulator output) |
| P2 | Simulator | `/simulator` | Main view: replay one real day of the Helios Venus cluster (September 2020) for one team queue under a chosen policy, and compare two policies. Side panel: add your own jobs (built in C2–C4). | Section 2a, plus `GET /api/setup` and `POST /api/simulate` |
| P3 | Results and observations | `/results` | Read the lab fair rerun (10 seeds, 3 policies), the Helios results and the observations. Replay one real lab seed. Each number shows its source file. | `GET /api/lab`, `GET /api/home`, `GET /api/replay` |
| P4 | Industry tools | `/industry` | Read what Kueue, Volcano and Slurm do, their queue rules, which of our policies is closest, and what we modelled and did not model. | New `GET /api/industry`. Each claim quotes an official documentation page, with a link and the date it was checked. |

## 2a. P2 backend: Venus replay (H)

Facts measured on 2026-12-17 (scratchpad probes `venus_probe.py`, `venus_probe2.py`; trace `traces/helios_raw/data/Venus/`):
September 2020 has 29,254 rows; GPU jobs that ran: 311 to 1,992 per day (median 956; busiest 2020-09-09).
Venus has 18 team queues (VCs); quotas on 2020-09-01 sum to 1,064 GPUs; `vcEhP` and `vcaC7` have quota < 8 and are skipped (as in E12–E14).
One day, all VCs: simulation 0.23–0.54 s per policy once the jobs are in memory. Reading the 25 MB CSV per VC takes about 19 s, so the CSV must not be read per request.
Run times: median 195 s, 99th percentile 263,089 s, maximum 1,286,670 s. On 2020-09-09, the last job ends 306 h after the day starts.

- H1 Data file: a build script writes `website/data/venus_sep2020.csv.gz` once from the raw trace, with the same filter as `gpusim.traces.load_helios` (GPU jobs that ran; submit in September). The raw trace stays out of the website folder.
- H2 Cluster: each VC is its own cluster with `servers = quota // 8`, `gpus_per_server = 8`, using the 2020-09-01 quota (same as E14). Jobs queue only inside their VC.
- H3 `GET /api/venus/days`: each September day, with its job count per VC.
- H4 `POST /api/venus/replay {day, vc, policy}`: returns per-job records (`id`, `arrival`, `start`, `end`, `ngpu`, `gpus`, `wait`, `jct`), the rejected jobs (larger than the VC), the means, the VC's GPU count, and Helios's real wait per job (from `start_time`).
- H5 Same as offline: for any day, VC and policy, the result equals `simulate(load_helios(raw, vc, day, day+1), ...)` called directly. This is a test, run on at least 3 days × 6 policies.
- H6 Same input gives the same output. A bad day, VC or policy gets 422. Over 5 s gets 503.
- H7 Labels on the page: (a) the day starts with an empty cluster, so the numbers differ from the full-month E14; (b) PBF here uses the simple R18 predictor, not the E14 GBDT; (c) SJF and backfill use predicted run times (`online=True`).
- H8 The animation shows the first 24 h after the day starts. The metrics cover every job submitted that day, even jobs that end later.

## 3. Layout and look (L)

- L1: Use the screen width. Content may be up to about 1440 px wide; no narrow centre column. Use two columns at 1024 px and wider, and one column below that.
- L2: Navigation shows all 4 pages and stays visible.
- L3: One visual style for all pages, chosen with the UI UX Pro Max skill. No decoration that carries no information: no stock gradients, emoji, filler hero text or rows of identical cards.
- L4: Animations show real schedule events only. Transitions are 300 ms or less. With `prefers-reduced-motion`, show the steps without motion.
- L5: Check every page by screenshot at 1440 px and 390 px. The team lead approves the look.

## 4. Data (D)

- D1: Never invent data. Every number comes from the API, which reads the project's result files or runs the real simulator. Write "Not captured" where there is no evidence.
- D2: Industry text (P4) states only what the official docs say. Our "Kueue-style" policy is named that way, not "Kueue" (README D10).

## 5. Kept from v3

- Simulator rules V1–V8 in `REQUIREMENTS_WEB.md` §5b, with their tests: limits, the past stays fixed, results match a direct run.
- Stack: React + TypeScript (Vite) and FastAPI.

## 6. Tests (T)

- T1: The existing simulator and API correctness tests keep passing.
- T2: Each page has one render test using an API fixture.
- T3: Build passes, TypeScript has no errors, and the browser console shows no errors on any page.

## 7. Removed to cut overhead (needs approval)

- R-1: The "no digits in code text" scan (S2) and the rule that all page words come from the API. They cost time and gave no visible benefit. Data numbers still come only from the API (D1).
- R-2: The old Streamlit site (`app.py`, `pages/`, `ui/`, `tests/pages/`, `tests_blind/test_blind_web.py`). Delete it only after approval.
- R-3: `DESIGN_WEB.md` is frozen and no longer updated.

## 8. Open decisions

- Which pages the teammate builds and which Claude builds, so work is not done twice.

## 9. Change log

- 2026-12-17: v4 draft, 4 pages (team lead's request).
