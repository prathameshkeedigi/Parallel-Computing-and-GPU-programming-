"""V1/V2 (REQUIREMENTS.md): calibrate on E3, predict E4 (held out).
Inputs (../results): profile.csv (E1), interference.csv (E2), sched_*_s{1,2}.csv (E3),
trace_seed*.csv + sched_*_seed*.csv (E4). Output: validation_E4.csv + printed table.

Choices (stated, not silent):
- duration (s) = iters x mean ms_per_iter of (model, batch) in profile.csv / 1000.
- slowdown[k] = mean of cnn and transformer slowdown at k in interference.csv (only models measured).
- startup_s = mean over E3 slots=1 runs of (end_s - start_s - iters*ms_per_iter/1000), FIFO and SJF.
  E3 is used ONLY for this one number; E4 is never used to tune anything.
- SJF estimate = same rule as the lab scheduler (iters x profile ms; E4 combos are all profiled).
- Cluster = 1 server x 1 GPU, slots_per_gpu = lab --slots.
"""
import csv, os, statistics as st
from gpusim import Job, simulate

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rd = lambda f: list(csv.DictReader(open(os.path.join(RES, f))))

prof = {}
for r in rd("profile.csv"):
    prof.setdefault((r["model"], int(r["batch"])), []).append(float(r["ms_per_iter"]))
ms = {k: st.mean(v) for k, v in prof.items()}

sd = {}
for r in rd("interference.csv"):
    sd.setdefault(int(r["k"]), []).append(float(r["slowdown"]))
slowdown = {k: st.mean(v) for k, v in sd.items()}

gaps = [float(r["end_s"]) - float(r["start_s"]) - int(r["iters"]) * float(r["ms_per_iter"]) / 1000
        for p in ("fifo", "sjf") for r in rd(f"sched_{p}_s1.csv")]
startup = st.mean(gaps)
print(f"slowdown={ {k: round(v, 3) for k, v in slowdown.items()} }  "
      f"startup_s={startup:.3f} (E3, n={len(gaps)}, range {min(gaps):.2f}-{max(gaps):.2f})")

rows = []
for seed in (1, 2, 3):
    tr = rd(f"trace_seed{seed}.csv")
    jobs = [Job(r["job"], float(r["arrival_s"]), 1, int(r["iters"]) * ms[(r["model"], int(r["batch"]))] / 1000)
            for r in tr]
    for slots in (1, 2):
        for pol in ("fifo", "sjf"):
            sim = simulate(jobs, slots_per_gpu=slots, policy=pol, slowdown=slowdown, startup_s=startup)
            lab = rd(f"sched_{pol}_s{slots}_seed{seed}.csv")
            lab_jct = st.mean(float(r["jct_s"]) for r in lab)
            lab_mk = max(float(r["end_s"]) for r in lab)
            s_jct, s_mk = sim.metrics["avg_jct"], sim.metrics["makespan"]
            rows.append(dict(seed=seed, policy=pol, slots=slots, lab_avg_jct=round(lab_jct, 2),
                             sim_avg_jct=round(s_jct, 2), jct_err_pct=round(100 * (s_jct - lab_jct) / lab_jct, 1),
                             lab_makespan=round(lab_mk, 2), sim_makespan=round(s_mk, 2),
                             mk_err_pct=round(100 * (s_mk - lab_mk) / lab_mk, 1)))

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "validation_E4.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)

# ranking agreement: within each (seed, slots), does sim order FIFO vs SJF like the lab? and s1 vs s2 per policy?
def agree(key_fixed, key_var):
    ok = tot = 0
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in key_fixed), []).append(r)
    for g in groups.values():
        a, b = g
        tot += 1
        ok += (a["lab_avg_jct"] < b["lab_avg_jct"]) == (a["sim_avg_jct"] < b["sim_avg_jct"])
    return f"{ok}/{tot}"
print("ranking FIFO vs SJF agree:", agree(("seed", "slots"), "policy"))
print("ranking s1 vs s2 agree:   ", agree(("seed", "policy"), "slots"))
print("mean |JCT err| %:", round(st.mean(abs(r["jct_err_pct"]) for r in rows), 1),
      " mean |makespan err| %:", round(st.mean(abs(r["mk_err_pct"]) for r in rows), 1))
