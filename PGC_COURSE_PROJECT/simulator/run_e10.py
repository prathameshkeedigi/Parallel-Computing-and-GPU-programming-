"""E10 (REQUIREMENTS.md): PBF on Helios Venus, September 2020, same setup as validate_p12.py.
P12 Table 3 (P12.md lines 421-430), Venus: avg JCT FIFO 64,702 / SJF 21,095 / QSSF 18,349 s;
avg queue FIFO 52,933 / SJF 9,325 / QSSF 6,580 s; queued jobs FIFO 15,336 / SJF 8,353 / QSSF 3,713.
PBF pre-history: Venus GPU jobs submitted 2020-04-01 .. 2020-08-31 (P12 trains on Apr-Aug, P12.md line 403).
Output: results_e10.csv."""
import csv, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gpusim import simulate
from gpusim.traces import load_helios

D = os.path.join(HERE, "..", "traces", "helios_raw", "data", "Venus") + os.sep
POL = sys.argv[1:] or ["fifo", "sjf", "backfill", "pbf"]
q = next(r for r in csv.DictReader(open(D + "cluster_gpu_number.csv")) if r["date"] == "2020-09-01")
vcs = sorted({r["vc"] for r in csv.DictReader(open(D + "cluster_log.csv"))})
pre, _ = load_helios(D + "cluster_log.csv", start="2020-04-01 00:00:00", end="2020-09-01 00:00:00")
hist = [(j.user, j.num_gpus, j.duration) for j in pre]
print(f"pre-history jobs: {len(hist)}", flush=True)

tot = {p: dict(n=0, jct=0.0, wait=0.0, queued=0, hd=0, w1=0.0, n1=0, wm=0.0, nm=0, sec=0.0) for p in POL}
for vc in vcs:
    jobs, _ = load_helios(D + "cluster_log.csv", vc=vc, start="2020-09-01 00:00:00", end="2020-10-01 00:00:00")
    quota = int(q.get(vc, 0) or 0)
    if not jobs or quota < 8:
        continue
    size = {j.id: j.num_gpus for j in jobs}
    for p in POL:
        t0 = time.time()
        r = simulate(jobs, servers=quota // 8, gpus_per_server=8, policy=p, history=hist)
        a = tot[p]; a["sec"] += time.time() - t0
        for jid, x in r.jobs.items():
            a["n"] += 1; a["jct"] += x.jct; a["wait"] += x.wait; a["queued"] += x.wait > 0
            a["hd"] += (x.head_delay or 0) > 0
            if size[jid] == 1: a["w1"] += x.wait; a["n1"] += 1
            else: a["wm"] += x.wait; a["nm"] += 1
    print(f"{vc}: {len(jobs)} jobs done", flush=True)

rows = []
for p, a in tot.items():
    rows.append({"policy": p, "jobs": a["n"], "avg_jct_s": round(a["jct"] / a["n"]), "avg_queue_s": round(a["wait"] / a["n"]),
                 "queued_jobs": a["queued"], "avg_queue_1gpu_s": round(a["w1"] / a["n1"]),
                 "avg_queue_multigpu_s": round(a["wm"] / a["nm"]), "head_delayed_jobs": a["hd"], "sim_seconds": round(a["sec"])})
    print(rows[-1], flush=True)
out = os.path.join(HERE, "results_e10.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", out)
