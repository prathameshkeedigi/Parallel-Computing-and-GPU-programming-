import csv, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_dual")
os.makedirs(RES, exist_ok=True)
COMBOS = [(m, b) for m in ("mlp", "cnn", "lstm", "transformer") for b in (32, 128)]


def job_cmd(model, batch, iters, job="j0", gpus=1, dry=False):
    c = [sys.executable, os.path.join(HERE, "job.py"), "--model", model, "--batch", str(batch),
         "--iters", str(iters), "--job", job, "--gpus", str(gpus)]
    return c + (["--dry"] if dry else [])


LOGS = os.path.join(RES, "job_logs")
os.makedirs(LOGS, exist_ok=True)


def start(cmd, visible):
    """visible: list of physical GPU ids this process may use (sets CUDA_VISIBLE_DEVICES).
    stdout and stderr go to files (no pipe can fill up and block the job)."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, visible)))
    name = os.path.join(LOGS, cmd[cmd.index("--job") + 1] + f"_{os.getpid()}_{len(os.listdir(LOGS))}")
    out, err = open(name + ".out", "w"), open(name + ".err", "w")
    p = subprocess.Popen(cmd, stdout=out, stderr=err, text=True, env=env)
    p._files = (out, err, name)
    return p


def finish(proc):
    proc.wait()
    out, err, name = proc._files
    out.close(); err.close()
    text = open(name + ".out").read()
    if proc.returncode != 0 or not text.strip():
        raise RuntimeError("job failed (" + name + ".err):\n" + open(name + ".err").read()[-2000:])
    return json.loads(text.strip().splitlines()[-1])


def run(cmd, visible):
    return finish(start(cmd, visible))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote", path, flush=True)


def read_csv(name):
    p = os.path.join(RES, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []
