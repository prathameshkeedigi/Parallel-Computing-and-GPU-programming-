"""Lab trace -> gpusim.Job (W3.2, DS6). Re-written rule by rule from simulator/validate_dual.py lines 16-35,
because that script rewrites validation_dual.csv when imported (F1). Proven equal by golden test G2."""
import statistics

from core.loaders import read
from core.paths import Job

PROFILE_DIR = "lab_dual/results_dual"                       # E6/E7 profiles: the only timing inputs
_e6 = read(f"{PROFILE_DIR}/profile_gpu.csv", ["model", "batch", "ms_per_iter", "wall_s", "iters", "t_start", "t_end"])
_e7 = read(f"{PROFILE_DIR}/scaling.csv", ["model", "batch", "gpus", "ms_per_iter"])

# ms/iter per (ngpu, model, batch): E6 for 1 GPU, E7 rows with 2 GPUs
MS = {1: _e6.groupby(["model", "batch"]).ms_per_iter.mean().to_dict(),
      2: _e7[_e7.gpus.astype(str) == "2"].groupby(["model", "batch"]).ms_per_iter.mean().to_dict()}
INSIDE = float((_e6.wall_s - _e6.iters * _e6.ms_per_iter / 1000).mean())    # time inside a job outside iterations
_s = _e6.sort_values("t_start")
GAP = float(statistics.median(_s.t_start.values[1:] - _s.t_end.values[:-1]))   # median E6 gap: exit + launch
STARTUP = INSIDE + GAP                                       # 2.5737 s
PRED_DEFAULT = INSIDE + 2.0                                  # 4.1957 s


def jobs(seed, folder=PROFILE_DIR):
    t = read(f"{folder}/trace_seed{seed}.csv", ["id", "arrival", "user", "model", "batch", "ngpu", "iters"])
    return [Job(str(r.id), float(r.arrival), int(r.ngpu), int(r.iters) * MS[int(r.ngpu)][(r.model, r.batch)] / 1000,
                user=r.user) for r in t.itertuples()]


def history(seed, folder=PROFILE_DIR):
    h = read(f"{folder}/history_seed{seed}.csv", ["user", "ngpu", "runtime_s"])
    return [(r.user, int(r.ngpu), float(r.runtime_s)) for r in h.itertuples()]
