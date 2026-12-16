"""E1: speed and memory of each job type running ALONE. Output: results/profile.csv"""
import sys, os
from common import job_cmd, start, finish, write_csv, RES

dry = "--dry" in sys.argv
rows = []
for model in ["mlp", "cnn", "lstm", "transformer"]:
    for batch in [32, 128]:
        for rep in range(3):
            r = finish(start(job_cmd(model, batch, 200, f"{model}_b{batch}_r{rep}", dry)))
            r["rep"] = rep
            rows.append(r)
            print(model, batch, rep, r["ms_per_iter"], "ms/iter", r["peak_mem_mb"], "MB")
write_csv(os.path.join(RES, "profile_dry.csv" if dry else "profile.csv"), rows)
