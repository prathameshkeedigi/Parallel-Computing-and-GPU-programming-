# Project 23 Website: Current Status (2026-12-17)

Snapshot taken before the move from Streamlit to React + FastAPI. Every number below was measured on 2026-12-17.

## 1. What exists (phase 1 = pages 1, 2, 4)

| Part | Files | State |
|---|---|---|
| Requirements | `REQUIREMENTS_WEB.md` | v1, approved 2026-12-16 |
| Design | `DESIGN_WEB.md` | v1, approved 2026-12-17 |
| Data and logic (no UI library) | `core/` (11 files), `design/tokens.py`, `data/` (6 files) | Done, tested. **Kept unchanged by the move** |
| Streamlit UI | `app.py`, `pages/` (3 files), `ui/components.py` (232 lines in total) | Done. **Replaced by the move** |
| Tests | `tests/unit`, `tests/golden`, `tests/pages`, `tests_blind/` | See section 2 |
| Browser measurement | `test_logs/browser_check.py`, `browser_check.json`, `screens/` | Script works (Playwright 1.49.1 with the installed Chrome, OD2 still open) |
| Build logs | `test_logs/step1…step5_*.txt`, `step6_existing_suites.txt` | Red and green runs saved for build steps 1–5 |

## 2. Test results (2026-12-17, `python -m pytest tests tests_blind`)

| Group | Result |
|---|---|
| `tests/unit` + `tests/golden` | 292 passed, 3 failed |
| `tests/pages` (Streamlit AppTest) | 24 passed |
| `tests_blind` (independent agent, 42 tests) | 42 passed. First run: 40 passed, 2 failed (W1.1, W4.5); both were real defects and were fixed |
| **Total** | **358 passed, 3 failed** |
| Existing suites (Q4) | simulator 83 + 69, lab_dual 52 + 63: all pass (`test_logs/step6_existing_suites.txt`) |

The 3 failures are process checks, not code faults:
- Q7: no Anti-Gravity review recorded yet (`REVIEW_WEB.md` missing).
- Q9: manual browser checklist (`test_logs/manual_checklist.md`) not written.
- Q10: README folder map still says the website has no code.

## 3. Browser measurement (last full run, Chrome, widths 1440 / 1024 / 768 / 390)

| Rule | Measured | Result |
|---|---|---|
| A7 controls | slider at 0 on load and after 4 s; Next → 1; Previous restores caption; Play stops at the last frame (6) and stays | Pass |
| A8 smoothness | 53.2 frames/s during Play (rule ≥ 24) | Pass |
| D2 spacing | card padding 24 px, card gap 24 px | Pass (only when the CSS loads, see bug B1) |
| D4 text | smallest text 14 px, weight ≥ 400, longest line 67 characters (rule ≤ 75) | Pass |
| D5 ids | Job / Seed columns in Source Code Pro; equal-width digits in all tables | Pass; zero style not checked |
| D7 targets | all buttons and controls ≥ 44 px; one item under 24 px: the "SJF" tab (21 × 40 px) and, at 390 px, Streamlit's tab-scroll arrow (20 × 40 px) | **Fail** |
| D8 focus | every Tab-key stop visible on all 3 pages | Pass |
| D9 sideways scroll | only the tab bar at 390 px, inside its own box | Pass |
| D10 button labels | none wrap | Pass |

## 4. Known bugs (open, found 2026-12-17)

- **B1 Design CSS missing on direct visits.** Streamlit sends a `st.html` block that holds only `<style>` to a
  hidden "event container". When a visit starts on `/schedulers` or `/lab` (a link, a bookmark, a reload), that
  block never reaches the browser, so the 1200 px width, 24 px gaps and tab padding are lost. Measured: page gap
  16 px instead of 24, page max width 100 % instead of 1200 px, tab padding 0 instead of 8 px. A visit that
  starts on Home is fine. Moving the call after `st.navigation()` did not help (reverted). The exact line inside
  Streamlit was not found. No page test caught it, because AppTest runs without a browser.
- **B2 "SJF" tab 21 px wide (D7).** Most likely caused by B1 (the tab padding rule is not applied). Not proven.
- **B3 Styling depends on library internals.** D7 and D8 fixes use `data-baseweb` and `role` selectors, and
  Plotly needed `theme=None` to keep 14 px text. A Streamlit update can break these without warning.

## 5. Decision (team lead, 2026-12-17)

Move the user interface from Streamlit to **React + FastAPI**, because Streamlit does not give enough control
over the design rules (bugs B1–B3). The data and logic (`core/`, `design/`, `data/`) and their 295 unit and
golden tests stay as they are. The plan is in `REQUIREMENTS_WEB.md` (v2 changes) and `DESIGN_WEB.md`
(section 12). The Streamlit files stay in place until the React site passes all checks; removing them needs
the team lead's approval.

## 6. Still open from phase 1 (carried into the move)

- Q7 Anti-Gravity review (after the React site is built).
- Q9 browser checklist (re-measured on the React site).
- Q10 README update.
- OD2 (Playwright as a test tool) still open; it is used only as a measuring script.

## Update 2026-12-17 (v3, interactive simulator)

- v3 approved: 2 pages, Simulator (`/`) and Results (`/results`); REQUIREMENTS_WEB section 5b (V1-V9), DESIGN_WEB section 13.
- C1 docs done. C2 done: `POST /api/simulate`, `GET /api/setup`, `GET /api/results` in `api/main.py`;
  `core/sim_runner.run_custom`; tests `tests/api_tests/test_simulate.py` (30 pass). V6 (adding a job never changes
  the past) passes for all six policies on 25 random job sets each.
- Full suite (`test_logs/c2_green.txt`): 380 passed, 4 failed (Q3: S5, S6, V2, V3 = web tests in C3/C4; Q7, Q9, Q10 = C6).
- Next: C3 web foundation (`npm install`, React + TypeScript), C4 Simulator page, C5 Results page, C6 verify.
- C3 done (web foundation): `web/` (React 19 + TypeScript 5.9.3, Vite 8, exact versions, lockfile; plotly.js-dist-min
  3.5.0 = the plotly.js version Python Plotly 6.7.0 targets); `design/tokens.py` FONT = "Source Sans 3" and `css_vars()`
  -> `web/src/tokens.css`; `web/src/styles.css`, `types.ts`, `api.ts`, `format.ts`, `components.tsx`.
  Tests: `tests/unit/test_web.py` (D1, D17, S2, S5, S6) and `web/src/components.test.tsx` (6 Vitest).
  Logs: `test_logs/c3_green.txt` 386 passed, 4 failed (Q3: V2, V3 = C4; Q7, Q9, Q10 = C6); `test_logs/c3_vitest.txt` 6 passed.
- C4 done (Simulator page): `web/src/pages/Simulator.tsx`, `web/src/sim.ts` (view at time t from the returned
  schedule only), `web/src/main.tsx` (router: `/`); page words from `api/views.simulator()` via `/api/setup`.
  Chart library now loads only when a chart is shown. Browser probe (Chrome, uvicorn port 8599): load example, step,
  add job, direct reload work; no console errors, no outside requests; no sideways scroll and buttons >= 44 px at
  1440/1024/768/390. Logs: `test_logs/c4_green.txt`, `test_logs/c4_vitest.txt`.
- 2026-12-17: the team lead rejected the C4 look (content squeezed into a narrow centre column). Handed to a
  teammate for a new UI with four sections: policy animations, the simulator, lab results and observations, and
  industry tools. Added `website/.gitignore` and pinned fastapi, uvicorn and httpx in `requirements.txt`.
