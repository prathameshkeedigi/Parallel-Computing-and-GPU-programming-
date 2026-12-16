"""Root-cause analysis of PBF on Helios Venus, September 2020 (same setup as run_e10.py).
Ablation: each variant changes ONE thing. Predictions = the exact `pred` values PBF computed at arrival (R18).
  A  sjf, est = duration                  exact runtime order, no backfill
  B  sjf, est = ngpu x duration           exact GPU-time order, no backfill
  C  pbf, perfect predictions             exact GPU-time order + backfill
  D  sjf, est = pred                      predicted runtime order, no backfill
  E  sjf, est = ngpu x pred               predicted GPU-time order, no backfill
  F  pbf (R18 predictor)                  predicted GPU-time order + backfill   (= our PBF)
Plus: prediction accuracy and where the waiting goes in F. Output: printed, and rca_pbf.csv."""
import csv, os, sys, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gpusim import Job, simulate
from gpusim.traces import load_helios

D = os.path.join(HERE, "..", "traces", "helios_raw", "data", "Venus") + os.sep
q = next(r for r in csv.DictReader(open(D + "cluster_gpu_number.csv")) if r["date"] == "2020-09-01")
vcs = sorted({r["vc"] for r in csv.DictReader(open(D + "cluster_log.csv"))})
pre, _ = load_helios(D + "cluster_log.csv", start="2020-04-01 00:00:00", end="2020-09-01 00:00:00")
hist = [(j.user, j.num_gpus, j.duration) for j in pre]
V = "ABCDEF"; res = {v: {} for v in V}; jobinfo = {}
for vc in vcs:
    jobs, _ = load_helios(D + "cluster_log.csv", vc=vc, start="2020-09-01 00:00:00", end="2020-10-01 00:00:00")
    quota = int(q.get(vc, 0) or 0)
    if not jobs or quota < 8: continue
    kw = dict(servers=quota // 8, gpus_per_server=8)
    F = simulate(jobs, policy="pbf", history=hist, **kw)
    pred = {k: x.pred for k, x in F.jobs.items()}
    ok = [j for j in jobs if j.id in F.jobs]
    mk = lambda est: [Job(j.id, j.arrival, j.num_gpus, j.duration, est=est(j), user=j.user) for j in ok]
    runs = {"A": simulate(mk(lambda j: j.duration), policy="sjf", **kw),
            "B": simulate(mk(lambda j: j.num_gpus * j.duration), policy="sjf", **kw),
            "C": simulate([Job(j.id, j.arrival, j.num_gpus, j.duration, user="job" + j.id) for j in ok], policy="pbf",
                          history=[("job" + j.id, j.num_gpus, j.duration) for j in ok], **kw),
            "D": simulate(mk(lambda j: pred[j.id]), policy="sjf", **kw),
            "E": simulate(mk(lambda j: j.num_gpus * pred[j.id]), policy="sjf", **kw),
            "F": F}
    for v, r in runs.items():
        for k, x in r.jobs.items():
            res[v][k] = x
    for j in ok:
        jobinfo[j.id] = (j.num_gpus, j.duration, pred[j.id], vc)
    print(vc, len(ok), flush=True)

ids = list(jobinfo)
print("\n== Ablation (avg JCT s, avg wait s, avg wait 1-GPU, avg wait multi-GPU) ==")
rows = []
for v in V:
    w1 = [res[v][k].wait for k in ids if jobinfo[k][0] == 1]; wm = [res[v][k].wait for k in ids if jobinfo[k][0] > 1]
    row = {"variant": v, "avg_jct": round(st.mean(res[v][k].jct for k in ids)), "avg_wait": round(st.mean(res[v][k].wait for k in ids)),
           "wait_1gpu": round(st.mean(w1)), "wait_multi": round(st.mean(wm))}
    rows.append(row); print(row)
with open(os.path.join(HERE, "rca_pbf.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

print("\n== Prediction accuracy (pred / true duration) ==")
def acc(sel, name):
    r = [jobinfo[k][2] / jobinfo[k][1] for k in sel]
    print(f"{name:14s} n={len(r):6d} within2x={sum(0.5 <= x <= 2 for x in r)/len(r)*100:5.1f}%  "
          f"over>2x={sum(x > 2 for x in r)/len(r)*100:5.1f}%  under<0.5x={sum(x < 0.5 for x in r)/len(r)*100:5.1f}%  "
          f">10x off={sum(x > 10 or x < 0.1 for x in r)/len(r)*100:5.1f}%")
acc(ids, "all"); acc([k for k in ids if jobinfo[k][0] == 1], "1-GPU"); acc([k for k in ids if jobinfo[k][0] > 1], "multi-GPU")
print("\n== Where PBF's waiting goes (variant F), by prediction class ==")
tot = sum(res["F"][k].wait for k in ids)
for name, f in [("over>2x", lambda x: x > 2), ("within2x", lambda x: 0.5 <= x <= 2), ("under<0.5x", lambda x: x < 0.5)]:
    for g, gs in [("1-GPU", lambda n: n == 1), ("multi", lambda n: n > 1)]:
        sel = [k for k in ids if gs(jobinfo[k][0]) and f(jobinfo[k][2] / jobinfo[k][1])]
        if not sel: continue
        sw = sum(res["F"][k].wait for k in sel)
        print(f"{name:10s} {g:6s} jobs={len(sel):6d} ({len(sel)/len(ids)*100:4.1f}%)  avg wait={sw/len(sel):9,.0f}s  "
              f"share of all waiting={sw/tot*100:5.1f}%  (SJF-exact avg wait same jobs={st.mean(res['A'][k].wait for k in sel):8,.0f}s)")
hd = [k for k in ids if (res["F"][k].head_delay or 0) > 0]
print(f"\nhead-delayed jobs (started after first reservation): {len(hd)}; multi-GPU among them: "
      f"{sum(jobinfo[k][0] > 1 for k in hd)}; median head_delay={st.median(res['F'][k].head_delay for k in hd):,.0f}s")
by = {}
for k in ids:
    by.setdefault(jobinfo[k][3], []).append(res["F"][k].wait - res["A"][k].wait)
worst = sorted(by.items(), key=lambda kv: -sum(kv[1]))[:3]
print("VCs adding most extra wait vs SJF-exact (total extra wait-h):", [(v, round(sum(x) / 3600)) for v, x in worst])
better = sum(1 for k in ids if res["F"][k].wait < res["A"][k].wait - 1); worse = sum(1 for k in ids if res["F"][k].wait > res["A"][k].wait + 1)
print(f"jobs waiting less under PBF than SJF-exact: {better}; more: {worse}; same: {len(ids) - better - worse}")
