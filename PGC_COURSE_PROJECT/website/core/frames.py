"""Animation state from records only (A2-A5, DESIGN_WEB 7). A record is a dict:
id, arrival, start, end, gpus [int], ngpu, pred, dur (true runtime), reserved, head_delay, lag.
lag: measured runs log start_s after the decision; the lab loop polls every 0.05 s
(lab_dual/dual_scheduler.py, time.sleep(0.05)), so a job that arrived less than lag before a start
may have arrived after that decision and is not counted as passed over (DESIGN_WEB F10)."""
import math

POLL_S = 0.05                     # lab scheduler poll period (dual_scheduler.py)

from core.policies import POLICIES


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def records_from_result(res, jobs, gpus_per_server):
    """Simulated run: gpusim.Result + the Job list it was run on."""
    out = []
    for j in jobs:                                   # input order = tie-break order (F8)
        r = res.jobs[j.id]
        out.append({"id": j.id, "arrival": j.arrival, "start": r.start, "end": r.end, "ngpu": j.num_gpus,
                    "gpus": sorted(s * gpus_per_server + g for s, g in r.gpus), "pred": _num(r.pred),
                    "dur": j.duration, "reserved": _num(r.reserved), "head_delay": _num(r.head_delay), "lag": 0.0})
    return out


def records_from_sched(df):
    """Measured run: rows of a sched_*.csv (DS3/DS4); gpus "0+1" -> [0, 1]."""
    return [{"id": r.job, "arrival": r.submit_s, "start": r.start_s, "end": r.end_s, "ngpu": int(r.ngpu),
             "gpus": [int(g) for g in str(r.gpus).split("+")], "pred": _num(r.pred_s), "dur": r.est_s,
             "reserved": _num(r.reserved_s), "head_delay": _num(r.head_delay_s), "lag": POLL_S}
            for r in df.itertuples()]


def event_times(*runs):
    """Sorted unique arrival / start / end times; several runs share one clock (W2.4)."""
    return sorted({t for recs in runs for r in recs for t in (r["arrival"], r["start"], r["end"])})


def sort_value(r, policy, online):
    """The policy's documented queue key (F8): arrival | pred (true runtime if not online) | ngpu x pred."""
    k = POLICIES[policy].queue_key
    if k == "arrival":
        return r["arrival"]
    run = r["pred"] if online else r["dur"]
    return run if k == "pred" else r["ngpu"] * run


def _ordered(recs, keep, policy, online):
    idx = [(i, r) for i, r in enumerate(recs) if keep(r)]
    return [r for _, r in sorted(idx, key=lambda x: (sort_value(x[1], policy, online), x[1]["arrival"], x[0]))]


def queue_before(recs, t, policy, online):
    """Queue the scheduler saw for the starts at t: jobs starting at t, plus jobs that arrived at least lag
    before t and are still waiting."""
    return _ordered(recs, lambda r: r["start"] == t or r["arrival"] <= t - r["lag"] and t < r["start"],
                    policy, online)


def state(recs, t, policy, online, n_gpus=None):
    n = n_gpus or 1 + max(g for r in recs for g in r["gpus"])
    gpus = {g: None for g in range(n)}
    for r in recs:
        if r["start"] <= t < r["end"]:
            gpus.update({g: r["id"] for g in r["gpus"]})
    return {"t": t, "queue": _ordered(recs, lambda r: r["arrival"] <= t < r["start"], policy, online),
            "gpus": gpus,
            "bars": [{"id": r["id"], "gpu": g, "start": r["start"], "end": min(r["end"], t)}
                     for r in recs if r["start"] <= t for g in r["gpus"]]}
