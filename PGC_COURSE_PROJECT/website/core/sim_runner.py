"""The only caller of gpusim.simulate (Q4). Phase 1: the example set (W2.2) and the lab mapping (W3.2).
The 5 s time limit (W3.4) is added with page 3 in phase 3."""
import pandas as pd

from core import lab_trace
from core.paths import WEB, Job, simulate

EXAMPLE = {"servers": 1, "gpus_per_server": 4, "startup_s": 0, "pred_default": 5.0}   # DESIGN_WEB section 5


def example_jobs():
    d = pd.read_csv(WEB / "data" / "example_jobs.csv")
    return [Job(r.id, float(r.arrival), int(r.ngpu), float(r.duration), user=r.user) for r in d.itertuples()]


def example_history():
    d = pd.read_csv(WEB / "data" / "example_history.csv")
    return [(r.user, int(r.ngpu), float(r.runtime_s)) for r in d.itertuples()]


def run_example(policy, online=True):
    """online=True: SJF/backfill use predictions (W2.3); False = true runtimes ("Upper bound")."""
    return simulate(example_jobs(), policy=policy, history=example_history(), online=online, **EXAMPLE)


def run_lab(seed, policy, folder=lab_trace.PROFILE_DIR):
    """Dual-GPU lab set-up, settings as in simulator/validate_dual.py."""
    return simulate(lab_trace.jobs(seed, folder), servers=1, gpus_per_server=2, policy=policy,
                    startup_s=lab_trace.STARTUP, history=lab_trace.history(seed, folder),
                    pred_default=lab_trace.PRED_DEFAULT)


# v3 interactive simulator (REQUIREMENTS_WEB 5b, DESIGN_WEB 13)
LIMITS = {"jobs": 50, "servers": 4, "gpus_per_server": 8, "job_gpus": 32, "duration_s": 3600.0, "user_chars": 20,
          "seconds": 5.0}
REJECT_REASON = ("needs more GPUs than one server has and is not a whole number of servers "
                 "(simulator rule R4)")


def run_custom(jobs, servers, gpus_per_server, policy):
    """V5: user-pushed jobs on the user's cluster; predictions start from the example history (V4)."""
    res = simulate(jobs, servers=servers, gpus_per_server=gpus_per_server, policy=policy,
                   history=example_history(), online=True, startup_s=EXAMPLE["startup_s"],
                   pred_default=EXAMPLE["pred_default"])
    recs = []
    for j in jobs:
        if j.id in res.rejected:
            continue
        r = res.jobs[j.id]
        recs.append({"id": j.id, "user": j.user, "arrival": j.arrival, "start": r.start, "end": r.end,
                     "ngpu": j.num_gpus, "gpus": sorted(s * gpus_per_server + g for s, g in r.gpus),
                     "pred": r.pred if r.pred is not None else j.duration, "dur": j.duration,
                     "wait": r.start - j.arrival, "jct": r.end - j.arrival})
    n = len(recs) or 1
    return {"n_gpus": servers * gpus_per_server, "records": recs,
            "rejected": [{"id": i, "reason": REJECT_REASON} for i in res.rejected],
            "means": {"jct": sum(r["jct"] for r in recs) / n, "wait": sum(r["wait"] for r in recs) / n}}
