"""Typed CSV readers (DESIGN_WEB section 3). Paths relative to PGC_COURSE_PROJECT/. Read-only (WG4)."""
import pandas as pd
from core.paths import ROOT, WEB

FAIR_DIR, FIRST_DIR = "results_fair_seeds1-10", "lab_dual/results_dual"
FAIR_FILE = {"befifo": "befifo", "qssf": "qssf_r18", "pbf": "pbf_r18"}           # fair-rerun file names
SCHED_COLS = ["job", "ngpu", "submit_s", "start_s", "end_s", "wait_s", "jct_s", "gpus", "est_s", "pred_s",
              "reserved_s", "head_delay_s"]


def read(rel, cols, base=ROOT):
    df = pd.read_csv(base / rel)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{rel}: missing columns {missing}")
    return df


def uses_exact(run, policy):
    """First lab run: SJF and backfill saw the exact profiled runtime est_s, not the prediction
    (lab_dual/dual_scheduler.py line 4 and PRED default). Pass online = not uses_exact(...) to the frames."""
    return run == "first" and policy in ("sjf", "backfill")


def fair_summary():          # DS1
    return read("lab_dual/results_fair/fair_summary.csv",
                ["seed", "policy", "avg_jct_s", "avg_wait_2gpu_s", "max_wait_s", "makespan_s"])


def fair_pairs():            # DS2
    return read("lab_dual/results_fair/fair_pairs.csv",
                ["a", "b", "a_lower", "b_lower", "ties", "mean_diff_a_minus_b_s", "sign_test_p", "question", "verdict"])


def sched(run, policy, seed):  # DS3 (run="fair") / DS4 (run="first")
    rel = (f"{FAIR_DIR}/sched_{FAIR_FILE[policy]}_seed{seed}.csv" if run == "fair"
           else f"{FIRST_DIR}/sched_{policy}_seed{seed}.csv")
    return read(rel, SCHED_COLS)


def e14_results():           # DS10
    return read("simulator/e14_results.csv", ["test_month", "run", "avg_jct_s"])


def e14_stats():             # DS10
    return read("simulator/e14_stats.csv", ["A", "B", "scope", "mean_diff_s", "ci95_lo_s", "ci95_hi_s",
                                            "vc_wins_A", "vc_wins_B"])


def reference_values():      # DS11
    return read("data/reference_values.csv", ["id", "value", "unit", "source_file", "source_line", "note"], WEB)


def texts():                 # sentences copied word for word from README / DESIGN_WEB (WG6)
    return read("data/texts.csv", ["id", "text", "source_file"], WEB)


def run_log_minutes():       # fair rerun duration, "ALL DONE in <m> min" (results_fair_seeds1-10/run_log.txt)
    import re
    log = (ROOT / FAIR_DIR / "run_log.txt").read_text(encoding="utf-8", errors="replace")
    return float(re.search(r"ALL DONE in ([\d.]+) min", log).group(1))


def claims():                # DS13
    return read("data/claims.csv", ["kind", "text", "readme_section"], WEB)


def validation_dual():       # DS8 (read only; never import simulator/validate_dual.py, F1)
    return read("simulator/validation_dual.csv", ["seed", "policy", "lab_avg_jct", "sim_avg_jct", "jct_err_pct",
                                                  "lab_makespan", "sim_makespan", "makespan_err_pct"])
