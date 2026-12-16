"""E11 (REQUIREMENTS.md v4): PBF with the R18 predictor vs the GBDT (QSSF-style) predictor, normal (q=0.5) and
cautious (q=0.75), on Helios Venus September 2020. Fair baselines: SJF / backfill use each predictor's guesses.
Training / pre-history: Venus GPU jobs submitted 2020-04-01..2020-08-31 that ran AND ended before 2020-09-01.
Output: printed, e11_results.csv, e11_accuracy.csv."""
import csv, os, sys, time, statistics as st
from datetime import datetime
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gpusim import Job, simulate
from gpusim.traces import load_helios
from gpusim.gbdt import QSSFPredictor

D = os.path.join(HERE, "..", "traces", "helios_raw", "data", "Venus") + os.sep
F = "%Y-%m-%d %H:%M:%S"; ts = lambda s: datetime.strptime(s, F).timestamp()
T0, T1 = "2020-04-01 00:00:00", "2020-09-01 00:00:00"

rows, late = [], 0                                   # same filter as load_helios (R14-R16) + ended before T1
for r in csv.DictReader(open(D + "cluster_log.csv", newline="")):
    if not (T0 <= r["submit_time"] < T1) or int(r["gpu_num"]) < 1:
        continue
    dur = float(r["duration"] or 0)
    if dur <= 0 or not r["start_time"]:
        continue
    if r["end_time"] >= T1:
        late += 1; continue
    s = datetime.strptime(r["submit_time"], F)
    rows.append({"user": r["user"], "num_gpus": int(r["gpu_num"]), "vc": r["vc"], "cpu_num": int(r["cpu_num"]),
                 "node_num": int(r["node_num"]), "hour": s.hour, "weekday": s.weekday(),
                 "submit_ts": ts(r["submit_time"]), "end_ts": ts(r["end_time"]), "duration": dur})
print(f"training rows {len(rows)}; excluded (still running on Sept 1) {late}", flush=True)
hist = [(r["user"], r["num_gpus"], r["duration"]) for r in sorted(rows, key=lambda r: r["end_ts"])]   # finish order

t = time.time()
G = {"GBDT q=0.5": QSSFPredictor(rows, q=0.5, lam=0.5, seed=0),
     "GBDT q=0.75": QSSFPredictor(rows, q=0.75, lam=0.5, seed=0)}
print(f"GBDT models trained in {time.time() - t:.0f} s", flush=True)

q = next(r for r in csv.DictReader(open(D + "cluster_gpu_number.csv")) if r["date"] == "2020-09-01")
vcs = sorted({r["vc"] for r in csv.DictReader(open(D + "cluster_log.csv"))})
PRED = ["R18", "GBDT q=0.5", "GBDT q=0.75"]
NAMES = ["FIFO", "SJF (exact)", "Backfill (exact)"] + [f"{p} {x}" for p in PRED for x in ("PBF", "SJF", "Backfill")]
res = {v: {} for v in NAMES}; info = {}; preds = {p: {} for p in PRED}
for vc in vcs:
    jobs, _ = load_helios(D + "cluster_log.csv", vc=vc, start="2020-09-01 00:00:00", end="2020-10-01 00:00:00")
    quota = int(q.get(vc, 0) or 0)
    if not jobs or quota < 8: continue
    kw = dict(servers=quota // 8, gpus_per_server=8)
    pbf = {"R18": simulate(jobs, policy="pbf", history=hist, **kw)}
    for p in PRED[1:]:
        pbf[p] = simulate(jobs, policy="pbf", predictor=G[p].clone(), **kw)
    ok = [j for j in jobs if j.id in pbf["R18"].jobs]
    mk = lambda est: [Job(j.id, j.arrival, j.num_gpus, j.duration, est=est(j), user=j.user) for j in ok]
    runs = {"FIFO": simulate(mk(lambda j: j.duration), policy="fifo", **kw),
            "SJF (exact)": simulate(mk(lambda j: j.duration), policy="sjf", **kw),
            "Backfill (exact)": simulate(mk(lambda j: j.duration), policy="backfill", **kw)}
    for p in PRED:
        pr = {k: x.pred for k, x in pbf[p].jobs.items()}
        preds[p].update(pr)
        runs[f"{p} PBF"] = pbf[p]
        runs[f"{p} SJF"] = simulate(mk(lambda j: pr[j.id]), policy="sjf", **kw)
        runs[f"{p} Backfill"] = simulate(mk(lambda j: pr[j.id]), policy="backfill", **kw)
    for v, r in runs.items():
        res[v].update(r.jobs)
    for j in ok:
        info[j.id] = (j.num_gpus, j.duration)
    print(vc, len(ok), f"{time.time() - t:.0f} s", flush=True)

ids = list(info); out = []
print("\n== Results (s) ==")
for v in NAMES:
    w = [res[v][k].wait for k in ids]
    row = {"run": v, "jobs": len(ids), "avg_jct_s": round(st.mean(res[v][k].jct for k in ids)),
           "avg_wait_s": round(st.mean(w)),
           "wait_1gpu_s": round(st.mean(res[v][k].wait for k in ids if info[k][0] == 1)),
           "wait_multi_s": round(st.mean(res[v][k].wait for k in ids if info[k][0] > 1)),
           "queued_jobs": sum(x > 0 for x in w), "p99_wait_s": round(sorted(w)[int(0.99 * (len(w) - 1))])}
    out.append(row); print(row)
with open(os.path.join(HERE, "e11_results.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)

print("\n== Prediction accuracy (pred / true duration) ==")
acc = []
for p in PRED:
    for g, sel in [("all", ids), ("1-GPU", [k for k in ids if info[k][0] == 1]), ("multi-GPU", [k for k in ids if info[k][0] > 1])]:
        r = [preds[p][k] / info[k][1] for k in sel]
        a = {"predictor": p, "jobs": g, "n": len(r),
             "within_2x_pct": round(100 * sum(0.5 <= x <= 2 for x in r) / len(r), 1),
             "under_0.5x_pct": round(100 * sum(x < 0.5 for x in r) / len(r), 1),
             "over_2x_pct": round(100 * sum(x > 2 for x in r) / len(r), 1),
             "off_10x_pct": round(100 * sum(x > 10 or x < 0.1 for x in r) / len(r), 1)}
        acc.append(a); print(a)
with open(os.path.join(HERE, "e11_accuracy.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(acc[0])); wr.writeheader(); wr.writerows(acc)
