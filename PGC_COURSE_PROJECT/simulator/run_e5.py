"""E5 (REQUIREMENTS.md): scale experiment on the Helios Venus trace, one VC, 7-day windows.
Usage: python run_e5.py [VC] [first-days...]   Output: results_e5.csv (one row per window x policy x placement)."""
import csv, os, sys, time, statistics as st
from datetime import datetime, timedelta
from gpusim import simulate
from gpusim.traces import load_helios, cluster_for, scale_arrivals

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "traces", "helios_raw", "data", "Venus")
VC = sys.argv[1] if len(sys.argv) > 1 else "vcEwI"            # VC with the most GPU jobs in Venus
KS = [float(x) for x in os.environ.get("KS", "1 2 4 8").split()]  # R17 load factors
DAYS = sys.argv[2:] or [f"2020-0{m}-01" for m in range(4, 10)]  # first week of Apr..Sep 2020
rows = []
for d in DAYS:
    end = (datetime.strptime(d, "%Y-%m-%d") + timedelta(days=7)).strftime("%Y-%m-%d")
    jobs, info = load_helios(os.path.join(D, "cluster_log.csv"), vc=VC, start=d + " 00:00:00", end=end + " 00:00:00")
    S, G = cluster_for(os.path.join(D, "cluster_gpu_number.csv"), VC, d)
    real_wait = st.mean(info["real_wait"].values())
    for k in KS:
     js = scale_arrivals(jobs, k)
     for pol in ("fifo", "sjf", "backfill"):
        for plc in ("best_fit", "first_fit"):
            t = time.time()
            r = simulate(js, servers=S, gpus_per_server=G, policy=pol, placement=plc)
            m = r.metrics
            rows.append(dict(window=d, vc=VC, k=k, gpus=S * G, jobs=len(jobs), rejected=len(r.rejected), policy=pol,
                             placement=plc, avg_jct_h=round(m["avg_jct"] / 3600, 3), avg_wait_h=round(m["avg_wait"] / 3600, 3),
                             makespan_h=round(m["makespan"] / 3600, 2), utilization=round(m["utilization"], 3),
                             frag_gpu_h=round(m["frag_gpu_s"] / 3600, 1), jain=round(m["jain"], 4),
                             real_slurm_wait_h=round(real_wait / 3600, 3), sim_s=round(time.time() - t, 1)))
            print(rows[-1], flush=True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_e5.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
