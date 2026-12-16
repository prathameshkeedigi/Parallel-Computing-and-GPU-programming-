"""One command for the dual-GPU lab work.
  python run_dual.py --check          ~1 min: GPUs visible? 2-GPU job works? (picks DataParallel or manual fallback)
  python run_dual.py                  ~45-55 min: E6 -> E7 -> E8 (fifo, sjf, backfill, then our pbf; seeds 1,2,3), then results_dual.zip
  python run_dual.py --only e8        run one part again (e6 | e7 | e8)
  python run_dual.py --fair           fair rerun (R26, Option A): befifo, qssf, pbf x seeds 1-10 = 30 runs, ~85 min;
                                      qssf and pbf use the R18 predictor, befifo uses no runtime;
                                      outputs in results_fair/, then results_fair_seeds1-10.zip
                                      (--seeds 1-4 / --policies fifo,sjf,... to change the plan)
  python run_dual.py --dry --quick    logic test without a GPU (laptop)"""
import argparse, os, shutil, subprocess, sys, time
from common import HERE, RES, job_cmd, run
from fair import parse_seeds, parse_policies, fair_plan

ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true"); ap.add_argument("--dry", action="store_true")
ap.add_argument("--quick", action="store_true", help="1 rep, 8 jobs, seed 1 (logic test)")
ap.add_argument("--only", choices=["e6", "e7", "e8"])
ap.add_argument("--redo", action="store_true", help="run parts again even if their CSV exists")
ap.add_argument("--fair", action="store_true", help="fair rerun (R26): six policies, same predictor")
ap.add_argument("--seeds", default=None, help="fair rerun seeds, e.g. 1-4 or 5,6,7 (default 1-10)")
ap.add_argument("--policies", default=None, help="fair rerun policies (default befifo,qssf,pbf)")
ap.add_argument("--any-gpu", action="store_true", help="fair rerun on GPUs other than 2 x RTX 4500 Ada (logged)")
a = ap.parse_args()
FAIR = os.path.join(HERE, "results_fair")
OUTDIR = FAIR if a.fair else RES
os.makedirs(OUTDIR, exist_ok=True)
LOG = os.path.join(OUTDIR, "run_log.txt")
SEEDS = parse_seeds(a.seeds) if a.fair else None
POLS = parse_policies(a.policies) if a.fair else None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True); open(LOG, "a", encoding="utf-8").write(line + "\n")


def check():
    if a.dry:
        log("dry mode: GPU check skipped"); return "dataparallel"
    q = subprocess.run([sys.executable, "-c", "import torch;n=torch.cuda.device_count();"
                        "print(torch.__version__, torch.cuda.is_available(), n, '|', "
                        "', '.join(torch.cuda.get_device_name(i) for i in range(n)))"], capture_output=True, text=True)
    if q.returncode != 0:
        sys.exit("STOP: PyTorch not working:\n" + q.stderr[-1500:])
    log("torch version, CUDA available, GPU count | names: " + q.stdout.strip())
    n = int(q.stdout.split()[2])
    if n < 2:
        sys.exit("STOP: fewer than 2 GPUs visible. Send this output to Claude.")
    if a.fair:                     # R26.4: same GPU model as the first lab run
        names = q.stdout.split("|", 1)[1].split(",")
        if not all("RTX 4500 Ada" in x for x in names[:2]):
            if not a.any_gpu:
                sys.exit("STOP: the fair rerun needs 2 x RTX 4500 Ada (the first-run machine). Found: "
                         + ", ".join(names) + ". Tell the team lead; do not use --any-gpu without approval.")
            log("WARNING: --any-gpu given, GPUs differ from the first run: " + ", ".join(names))
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout
    open(os.path.join(OUTDIR, "env_nvidia_smi.txt"), "w", encoding="utf-8").write(smi + "\n" + topo)
    for g in (0, 1):
        r = run(job_cmd("cnn", 32, 20, f"chk_g{g}"), [g]); log(f"GPU {g} alone OK: {r['device']} {r['ms_per_iter']} ms/iter")
    for mode in ("dataparallel", "manual"):
        os.environ["PGC_DP"] = mode
        try:
            r = run(job_cmd("cnn", 32, 20, "chk_dp", 2), [0, 1])
            log(f"2-GPU job OK with mode={mode}: {r['ms_per_iter']} ms/iter"); return mode
        except RuntimeError as e:
            log(f"2-GPU job FAILED with mode={mode}: {str(e).strip().splitlines()[-1]}")
    sys.exit("STOP: 2-GPU jobs fail in both modes. Send " + LOG + " to Claude.")


def py(script, *args):
    cmd = [sys.executable, os.path.join(HERE, script), *args] + (["--dry"] if a.dry else [])
    log("RUN " + " ".join(cmd[1:]))
    if subprocess.run(cmd).returncode != 0:
        sys.exit(f"STOP: {script} failed. Send the screen output and {LOG} to Claude.")


mode = check()
os.environ["PGC_DP"] = mode
log(f"2-GPU mode = {mode}")
if a.check:
    log("CHECK PASSED. Now run: python run_dual.py"); sys.exit(0)
reps = ["--reps", "1"] if a.quick else []
t0 = time.time()
done = lambda f: os.path.exists(os.path.join(RES, f)) and not a.redo   # finished parts are skipped
if a.fair and not (done("profile_gpu.csv") and done("scaling.csv")):
    sys.exit("STOP: --fair needs results_dual/profile_gpu.csv and scaling.csv from the first lab run (same traces).")
if a.only in (None, "e6") and not a.fair:
    py("profile_dual.py", *reps) if not done("profile_gpu.csv") else log("skip E6 (profile_gpu.csv exists)")
if a.only in (None, "e7") and not a.fair:
    py("scaling.py", *reps) if not done("scaling.csv") else log("skip E7 (scaling.csv exists)")
if a.fair:
    from trace_gen import out_name
    plan = fair_plan(SEEDS, POLS)
    log(f"fair rerun: policies {POLS}, seeds {SEEDS}, {len(plan)} runs (~{len(plan) * 2.8:.0f} min), outputs in {FAIR}")
    for i, (seed, pol) in enumerate(plan, 1):            # R26.2: seed by seed, rotated policy order
        f = os.path.join(FAIR, out_name(pol, "r18", seed, a.dry))
        if os.path.exists(f) and not a.redo:
            log(f"skip fair {pol} seed {seed} (already done)"); continue
        log(f"fair run {i}/{len(plan)}: seed {seed} {pol}")
        py("dual_scheduler.py", "--policy", pol, "--pred", "r18", "--seed", str(seed), "--out", FAIR,
           *(["--njobs", "8"] if a.quick else []))
elif a.only in (None, "e8"):
    seeds = [1] if a.quick else [1, 2, 3]
    # baselines first for every seed, our policy (pbf) last: a pbf failure cannot cost baseline data
    for seed, pol in [(s, p) for p in ("fifo", "sjf", "backfill") for s in seeds] + [(s, "pbf") for s in seeds]:
        if done(f"sched_{pol}_seed{seed}{'_dry' if a.dry else ''}.csv"):
            log(f"skip E8 {pol} seed {seed} (already done)"); continue
        py("dual_scheduler.py", "--policy", pol, "--seed", str(seed), *(["--njobs", "8"] if a.quick else []))
log(f"ALL DONE in {(time.time() - t0) / 60:.1f} min")
zname = (f"results_fair_seeds{SEEDS[0]}-{SEEDS[-1]}" if SEEDS == list(range(SEEDS[0], SEEDS[-1] + 1))
         else "results_fair_seeds" + "_".join(map(str, SEEDS))) if a.fair else "results_dual"
z = shutil.make_archive(os.path.join(HERE, zname), "zip", OUTDIR)
log(f"zipped -> {z}  (bring this file back)")
