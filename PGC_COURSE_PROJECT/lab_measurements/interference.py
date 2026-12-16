"""E2: slowdown when k jobs share ONE GPU (k = 1..4). Output: results/interference.csv
slowdown = ms_per_iter when shared / ms_per_iter when alone"""
import sys, os
from common import job_cmd, start, finish, write_csv, RES

dry = "--dry" in sys.argv
rows = []
for model in ["cnn", "transformer"]:
    base = None
    for k in [1, 2, 3, 4]:
        procs = [start(job_cmd(model, 64, 300, f"{model}_k{k}_{i}", dry)) for i in range(k)]
        res = [finish(p) for p in procs]
        mean_ms = sum(r["ms_per_iter"] for r in res) / k
        base = base or mean_ms
        span = max(r["t_end"] for r in res) - min(r["t_start"] for r in res)
        rows.append({"model": model, "k": k, "mean_ms_per_iter": round(mean_ms, 3),
                     "slowdown": round(mean_ms / base, 3), "makespan_s": round(span, 3),
                     "peak_mem_mb_each": max(r["peak_mem_mb"] for r in res)})
        print(rows[-1])
write_csv(os.path.join(RES, "interference_dry.csv" if dry else "interference.csv"), rows)
