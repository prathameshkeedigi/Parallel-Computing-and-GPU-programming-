"""E6: each (model, batch) alone on GPU 0, then alone on GPU 1 -> are the two GPUs equally fast?
Output: results_dual/profile_gpu.csv"""
import argparse, os
from common import COMBOS, job_cmd, run, write_csv, RES

ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--reps", type=int, default=2)
a = ap.parse_args()
rows = []
for gpu in (0, 1):
    for m, b in COMBOS:
        for r in range(a.reps):
            rec = run(job_cmd(m, b, 200, f"{m}_b{b}_g{gpu}_r{r}", 1, a.dry), [gpu])
            rec.update(gpu=gpu, rep=r); rows.append(rec); print(rec, flush=True)
write_csv(os.path.join(RES, "profile_gpu.csv"), rows)
