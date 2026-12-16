"""Fair comparison on Helios Venus, September 2020 (same setup as run_e10.py and rca_pbf.py).
SJF and EASY backfill are run twice: with the exact runtime (upper bound, P12 line 405) and with PBF's own
guesses (R18 `pred`, made at arrival from finished jobs only), so they face the same handicap as PBF.
No change to gpusim. Output: printed, and fair_baselines.csv."""
import csv, os, sys, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gpusim import Job, simulate
from gpusim.traces import load_helios

D = os.path.join(HERE, "..", "traces", "helios_raw", "data", "Venus") + os.sep
q = next(r for r in csv.DictReader(open(D + "cluster_gpu_number.csv")) if r["date"] == "2020-09-01")
vcs = sorted({r["vc"] for r in csv.DictReader(open(D + "cluster_log.csv"))})
pre, _ = load_helios(D + "cluster_log.csv", start="2020-04-01 00:00:00", end="2020-09-01 00:00:00")
hist = [(j.user, j.num_gpus, j.duration) for j in pre]
V = ["FIFO", "SJF (exact)", "Backfill (exact)", "SJF (guesses)", "Backfill (guesses)", "PBF (guesses)"]
res = {v: {} for v in V}; ngpu = {}
for vc in vcs:
    jobs, _ = load_helios(D + "cluster_log.csv", vc=vc, start="2020-09-01 00:00:00", end="2020-10-01 00:00:00")
    quota = int(q.get(vc, 0) or 0)
    if not jobs or quota < 8: continue
    kw = dict(servers=quota // 8, gpus_per_server=8)
    P = simulate(jobs, policy="pbf", history=hist, **kw)
    pred = {k: x.pred for k, x in P.jobs.items()}
    ok = [j for j in jobs if j.id in P.jobs]
    mk = lambda est: [Job(j.id, j.arrival, j.num_gpus, j.duration, est=est(j), user=j.user) for j in ok]
    runs = {"FIFO": simulate(mk(lambda j: j.duration), policy="fifo", **kw),
            "SJF (exact)": simulate(mk(lambda j: j.duration), policy="sjf", **kw),
            "Backfill (exact)": simulate(mk(lambda j: j.duration), policy="backfill", **kw),
            "SJF (guesses)": simulate(mk(lambda j: pred[j.id]), policy="sjf", **kw),
            "Backfill (guesses)": simulate(mk(lambda j: pred[j.id]), policy="backfill", **kw),
            "PBF (guesses)": P}
    for v, r in runs.items():
        res[v].update(r.jobs)
    for j in ok:
        ngpu[j.id] = j.num_gpus
    print(vc, len(ok), flush=True)

ids = list(ngpu); rows = []
for v in V:
    w = [res[v][k].wait for k in ids]
    row = {"policy": v, "jobs": len(ids),
           "avg_jct_s": round(st.mean(res[v][k].jct for k in ids)), "avg_wait_s": round(st.mean(w)),
           "wait_1gpu_s": round(st.mean(res[v][k].wait for k in ids if ngpu[k] == 1)),
           "wait_multi_s": round(st.mean(res[v][k].wait for k in ids if ngpu[k] > 1)),
           "queued_jobs": sum(x > 0 for x in w), "p99_wait_s": round(sorted(w)[int(0.99 * (len(w) - 1))])}
    rows.append(row); print(row)
with open(os.path.join(HERE, "fair_baselines.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
