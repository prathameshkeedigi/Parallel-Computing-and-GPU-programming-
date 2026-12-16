"""Diagnostic for E10: PBF rules (R19 GPU-time order + R20 backfill) with PERFECT predictions.
Trick (no code change): each job gets its own user id and the pre-history holds (that id, num_gpus, true duration),
so the R18 predictor returns the true duration. Separates 'ordering rule' from 'prediction error'. Output: printed."""
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gpusim import Job, simulate
from gpusim.traces import load_helios
D = os.path.join(HERE, "..", "traces", "helios_raw", "data", "Venus") + os.sep
q = next(r for r in csv.DictReader(open(D + "cluster_gpu_number.csv")) if r["date"] == "2020-09-01")
vcs = sorted({r["vc"] for r in csv.DictReader(open(D + "cluster_log.csv"))})
n = jct = wait = w1 = n1 = wm = nm = 0
for vc in vcs:
    jobs, _ = load_helios(D + "cluster_log.csv", vc=vc, start="2020-09-01 00:00:00", end="2020-10-01 00:00:00")
    quota = int(q.get(vc, 0) or 0)
    if not jobs or quota < 8: continue
    jobs = [Job(j.id, j.arrival, j.num_gpus, j.duration, user="job" + j.id) for j in jobs]
    r = simulate(jobs, servers=quota // 8, gpus_per_server=8, policy="pbf",
                 history=[("job" + j.id, j.num_gpus, j.duration) for j in jobs])
    for j in jobs:
        if j.id not in r.jobs: continue   # rejected by R4 (same 2 jobs as in validate_p12)
        x = r.jobs[j.id]; n += 1; jct += x.jct; wait += x.wait
        if j.num_gpus == 1: w1 += x.wait; n1 += 1
        else: wm += x.wait; nm += 1
print(f"pbf-oracle: jobs={n} avg_jct_s={jct/n:,.0f} avg_queue_s={wait/n:,.0f} queue_1gpu={w1/n1:,.0f} queue_multi={wm/nm:,.0f}")
