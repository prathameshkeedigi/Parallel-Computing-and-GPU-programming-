"""V3/V4 (REQUIREMENTS.md): predict the dual-GPU lab runs (E8) from E6/E7 only, then compare with the real E8 runs.
Inputs : ../lab_dual/results_dual/profile_gpu.csv (E6), scaling.csv (E7), trace_seed<N>.csv, history_seed<N>.csv
Truth  : ../lab_dual/results_dual/sched_<policy>_seed<N>.csv (never used as input)
Output : validation_dual.csv (one row per policy x seed)."""
import csv, os, statistics as st, sys
from itertools import combinations
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gpusim import Job, simulate

R = os.path.join(HERE, "..", "lab_dual", "results_dual")
rd = lambda f: list(csv.DictReader(open(os.path.join(R, f), encoding="utf-8")))
POL, SEEDS = ["fifo", "sjf", "backfill", "pbf"], [1, 2, 3]

e6, e7 = rd("profile_gpu.csv"), rd("scaling.csv")
ms = {1: {}, 2: {}}
for r in e6:
    ms[1].setdefault((r["model"], r["batch"]), []).append(float(r["ms_per_iter"]))
for r in e7:
    if r["gpus"] == "2":
        ms[2].setdefault((r["model"], r["batch"]), []).append(float(r["ms_per_iter"]))
inside = st.mean(float(r["wall_s"]) - int(r["iters"]) * float(r["ms_per_iter"]) / 1000 for r in e6)
e6s = sorted(e6, key=lambda r: float(r["t_start"]))
gap = st.median(float(b["t_start"]) - float(a["t_end"]) for a, b in zip(e6s, e6s[1:]))
STARTUP = inside + gap
print(f"startup_s = {inside:.3f} (inside job) + {gap:.3f} (median E6 gap: process exit + launch) = {STARTUP:.3f}")

rows = []
for s in SEEDS:
    trace = rd(f"trace_seed{s}.csv")
    hist = [(h["user"], int(h["ngpu"]), float(h["runtime_s"])) for h in rd(f"history_seed{s}.csv")]
    jobs = [Job(t["id"], float(t["arrival"]), int(t["ngpu"]),
                int(t["iters"]) * st.mean(ms[int(t["ngpu"])][(t["model"], t["batch"])]) / 1000, user=t["user"])
            for t in trace]
    for p in POL:
        sim = simulate(jobs, servers=1, gpus_per_server=2, policy=p, startup_s=STARTUP,
                       history=hist, pred_default=inside + 2.0)
        lab = rd(f"sched_{p}_seed{s}.csv")
        lj = st.mean(float(r["jct_s"]) for r in lab)
        lm = max(float(r["end_s"]) for r in lab) - min(float(r["submit_s"]) for r in lab)
        lw = st.mean(float(r["wait_s"]) for r in lab)
        lh = sum(1 for r in lab if r["head_delay_s"] not in ("", "0.0") and float(r["head_delay_s"]) > 0)
        m = sim.metrics
        rows.append({"seed": s, "policy": p, "lab_avg_jct": round(lj, 2), "sim_avg_jct": round(m["avg_jct"], 2),
                     "jct_err_pct": round((m["avg_jct"] - lj) / lj * 100, 1),
                     "lab_avg_wait": round(lw, 2), "sim_avg_wait": round(m["avg_wait"], 2),
                     "lab_makespan": round(lm, 2), "sim_makespan": round(m["makespan"], 2),
                     "makespan_err_pct": round((m["makespan"] - lm) / lm * 100, 1),
                     "lab_head_delayed": lh if p in ("backfill", "pbf") else "",
                     "sim_head_delayed": m["head_delayed"] if p in ("backfill", "pbf") else ""})

with open(os.path.join(HERE, "validation_dual.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
print(f"mean |avg JCT err| % = {st.mean(abs(r['jct_err_pct']) for r in rows):.1f}   "
      f"mean |makespan err| % = {st.mean(abs(r['makespan_err_pct']) for r in rows):.1f}")
agree = tot = 0
for s in SEEDS:
    d = {r["policy"]: r for r in rows if r["seed"] == s}
    for a, b in combinations(POL, 2):
        tot += 1
        agree += (d[a]["lab_avg_jct"] < d[b]["lab_avg_jct"]) == (d[a]["sim_avg_jct"] < d[b]["sim_avg_jct"])
    lr = sorted(POL, key=lambda p: d[p]["lab_avg_jct"]); sr = sorted(POL, key=lambda p: d[p]["sim_avg_jct"])
    print(f"seed {s}: lab rank {lr}  sim rank {sr}")
print(f"pairwise ranking agreement: {agree}/{tot}")
