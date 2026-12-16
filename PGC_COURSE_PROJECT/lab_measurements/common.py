import csv, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def job_cmd(model, batch, iters, job="j0", dry=False):
    c = [sys.executable, os.path.join(HERE, "job.py"), "--model", model, "--batch", str(batch),
         "--iters", str(iters), "--job", job]
    return c + (["--dry"] if dry else [])


def start(cmd):
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def finish(proc):
    out, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError("job failed:\n" + err)
    return json.loads(out.strip().splitlines()[-1])


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote", path)
