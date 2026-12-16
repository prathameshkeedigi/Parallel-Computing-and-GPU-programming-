"""E7: the same job (same global batch) on 1 GPU vs on 2 GPUs (DataParallel) -> speed-up of a gang job.
Output: results_dual/scaling.csv"""
import argparse, os
from common import COMBOS, job_cmd, run, write_csv, RES

ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--reps", type=int, default=2)
a = ap.parse_args()
rows = []
for m, b in COMBOS:
    for g in (1, 2):
        for r in range(a.reps):
            rec = run(job_cmd(m, b, 200, f"{m}_b{b}_x{g}_r{r}", g, a.dry), [0, 1][:g])
            rec.update(rep=r); rows.append(rec); print(rec, flush=True)
write_csv(os.path.join(RES, "scaling.csv"), rows)
