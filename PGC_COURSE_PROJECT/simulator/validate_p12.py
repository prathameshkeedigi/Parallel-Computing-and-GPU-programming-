"""External check (not written by us): reproduce P12 Helios Table 3, Venus, September 2020, FIFO and SJF.
P12 values (literature_survey/markdown_papers/G4_workload_traces/P12.md, Table 3, lines 421-430):
  avg JCT s: FIFO 64,702  SJF 21,095 | avg queue s: FIFO 52,933  SJF 9,325 | queued jobs: FIFO 15,336  SJF 8,353
Setup as P12 sec 4.2.3: per-VC queues, VC quota on 2020-09-01, SJF with exact durations, no backfill."""
import csv, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpusim import simulate
from gpusim.traces import load_helios
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "traces/helios_raw/data/Venus") + os.sep
q = next(r for r in csv.DictReader(open(D + "cluster_gpu_number.csv")) if r["date"] == "2020-09-01")
vcs = sorted({r["vc"] for r in csv.DictReader(open(D + "cluster_log.csv"))})
tot = {p: [0, 0.0, 0.0, 0] for p in ("fifo", "sjf")}; rej = 0; nojobs_quota0 = 0
for vc in vcs:
    jobs, info = load_helios(D + "cluster_log.csv", vc=vc, start="2020-09-01 00:00:00", end="2020-10-01 00:00:00")
    if not jobs: continue
    quota = int(q.get(vc, 0) or 0)
    if quota < 8: nojobs_quota0 += len(jobs); continue
    for p in tot:
        r = simulate(jobs, servers=quota // 8, gpus_per_server=8, policy=p)
        n = len(r.jobs); tot[p][0] += n; tot[p][1] += r.metrics["avg_jct"] * n; tot[p][2] += r.metrics["avg_wait"] * n
        tot[p][3] += sum(1 for x in r.jobs.values() if x.wait > 0)
        if p == "fifo": rej += len(r.rejected)
for p, (n, j, w, qn) in tot.items():
    print(f"{p}: jobs={n} avg_JCT_s={j/n:,.0f} avg_queue_s={w/n:,.0f} queued_jobs={qn}")
print("rejected (R4/too big for quota):", rej, " jobs in VCs with quota<8 on 2020-09-01 (skipped):", nojobs_quota0)
