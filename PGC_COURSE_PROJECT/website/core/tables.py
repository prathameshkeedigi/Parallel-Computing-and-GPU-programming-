"""Display tables (W2.5, W2.6, W4.1, W4.6). Each table carries attrs: source (one data set only, WG7),
label (evidence label), ids (policy ids per row), fmt (column formats)."""
from itertools import combinations

import pandas as pd

from core import facts, loaders, sim_runner as S
from core.paths import WEB
from core.policies import POLICIES

SIX = ("fifo", "sjf", "backfill", "qssf", "pbf", "befifo")
FAIR, FIRST = ("befifo", "qssf", "pbf"), ("fifo", "sjf", "backfill", "pbf")


def _df(rows, source, label, ids=None, fmt=None):
    d = pd.DataFrame(rows)
    d.attrs.update(source=source, label=label, ids=list(ids or []), fmt=fmt or {})
    return d


def _summary(pols, online, label):
    rows = []
    for p in pols:
        m = S.run_example(p, online).metrics
        rows.append({"Policy": POLICIES[p].name, "Avg JCT (s)": round(m["avg_jct"], 2),
                     "Avg wait (s)": round(m["avg_wait"], 2), "Makespan (s)": round(m["makespan"], 2)})
    return _df(rows, "example", label, pols)


def example_summary():
    return _summary(SIX, True, "simulated")


def example_upper_bound():
    """WG8: true-runtime rows in their own table, never ranked with the prediction rows."""
    return _summary(("sjf", "backfill"), False, "upper_bound")


def identical_pairs(online):
    sched = {p: sorted((j, r.start, r.end) for j, r in S.run_example(p, online).jobs.items()) for p in SIX}
    return [(POLICIES[a].name, POLICIES[b].name) for a, b in combinations(SIX, 2) if sched[a] == sched[b]]


def example_table():
    d = pd.read_csv(WEB / "data" / "example_jobs.csv")
    pred = {j: r.pred for j, r in S.run_example("pbf").jobs.items()}
    return _df({"Job": d.id, "Arrives (s)": d.arrival, "GPUs": d.ngpu, "True runtime (s)": d.duration,
                "Predicted runtime (s)": [int(pred[j]) if pred[j] == int(pred[j]) else pred[j] for j in d.id]},
               "example", "simulated")


def fair_verdicts():
    p = loaders.fair_pairs()
    p = p[p.question == "yes"]
    return _df({"Pair": [f"PBF vs {POLICIES[a].name}" for a in p.a], "Seeds PBF lower": list(p.b_lower),
                "Seeds other lower": list(p.a_lower), "Ties": list(p.ties),
                "Mean difference (s)": list(p.mean_diff_a_minus_b_s), "Sign test p": list(p.sign_test_p),
                "Verdict": list(p.verdict)}, "fair", "measured", fmt={"Sign test p": "{:g}"})


def fair_means():
    v = facts.get("FAIR_MEANS").value
    return _df([{"Policy": POLICIES[p].name, "Avg JCT (s)": v[p]["avg_jct_s"],
                 "Avg wait of 2-GPU jobs (s)": v[p]["avg_wait_2gpu_s"], "Max wait (s)": v[p]["max_wait_s"],
                 "Makespan (s)": v[p]["makespan_s"]} for p in FAIR], "fair", "measured", FAIR)


def fair_per_seed():
    s = loaders.fair_summary()
    return _df({"Seed": s.seed, "Policy": [POLICIES[p].name for p in s.policy], "Avg JCT (s)": s.avg_jct_s,
                "Avg wait of 2-GPU jobs (s)": s.avg_wait_2gpu_s, "Max wait (s)": s.max_wait_s,
                "Makespan (s)": s.makespan_s}, "fair", "measured")


SEEN = {"fifo": "none", "sjf": "exact profiled runtime (upper bound)",
        "backfill": "exact profiled runtime (upper bound)", "pbf": "predicted (R18)"}


def first_means():
    v = facts.get("FIRST_RUN_MEANS").value
    return _df([{"Policy": POLICIES[p].name, "Runtime seen": SEEN[p], "Avg JCT (s)": v[p]["avg_jct_s"],
                 "Avg wait of 2-GPU jobs (s)": v[p]["avg_wait_2gpu_s"]} for p in FIRST], "first", "not_fair", FIRST)


def records_table(recs, source):
    return _df([{"Job": r["id"], "GPUs": "+".join(map(str, r["gpus"])), "Arrived (s)": round(r["arrival"], 2),
                 "Started (s)": round(r["start"], 2), "Finished (s)": round(r["end"], 2)} for r in recs],
               source, "")
