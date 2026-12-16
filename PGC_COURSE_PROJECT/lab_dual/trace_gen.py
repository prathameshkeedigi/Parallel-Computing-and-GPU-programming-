"""E8 trace generation and trace safety (REQUIREMENTS_POLICY.md R25).
The generator is moved here unchanged from dual_scheduler.py: the random calls are in the same order, so a seed gives the
same jobs as in the first lab run (checked by tests/test_fair.py against results_dual/trace_seed1..3.csv)."""
import csv, math, os, random, statistics as st
from common import COMBOS, write_csv


def _read(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def load_speed(res):
    """Job speed (ms/iter) from the first-run files in folder `res`: 1-GPU = mean over both GPUs (E6),
    2-GPU = DataParallel (E7); fallback 10 ms/iter. Start-up estimate = time before the timed loop (E6), fallback 3.5 s."""
    ms = {1: {}, 2: {}}
    prof = _read(os.path.join(res, "profile_gpu.csv"))
    for r in prof:
        ms[1].setdefault((r["model"], int(r["batch"])), []).append(float(r["ms_per_iter"]))
    for r in _read(os.path.join(res, "scaling.csv")):
        if r["gpus"] == "2":
            ms[2].setdefault((r["model"], int(r["batch"])), []).append(float(r["ms_per_iter"]))
    speed = lambda g, k: st.mean(ms[g][k]) if ms[g].get(k) else 10.0
    gaps = [float(r["wall_s"]) - int(r["iters"]) * float(r["ms_per_iter"]) / 1000 for r in prof]
    return speed, (st.mean(gaps) if gaps else 3.5)


def make_trace(seed, njobs, p2, nusers, speed, startup):
    """Returns (trace, history). history = 8 past jobs per user (not run): (user, ngpu, runtime_s)."""
    rng = random.Random(seed)
    users = [f"u{i+1}" for i in range(nusers)]
    typical = {u: rng.choice([1, 2, 4, 8]) for u in users}               # each user's typical compute seconds

    def draw(u):      # compute seconds = typical x lognormal(sigma 0.8), clipped to 0.5-16 s
        return min(16.0, max(0.5, typical[u] * math.exp(rng.gauss(0, 0.8))))

    history = []
    for u in users:
        for _ in range(8):
            history.append((u, 2 if rng.random() < p2 else 1, round(startup + draw(u), 3)))
    trace, t = [], 0.0
    for i in range(njobs):
        m, b = rng.choice(COMBOS)
        g = 2 if rng.random() < p2 else 1
        u = rng.choice(users)
        iters = max(10, int(draw(u) * 1000 / speed(g, (m, b))))
        trace.append({"id": f"J{i+1:02d}", "arrival": round(t, 2), "user": u, "model": m, "batch": b, "ngpu": g,
                      "iters": iters, "est": round(startup + iters * speed(g, (m, b)) / 1000, 3)})
        t += rng.expovariate(1 / 3.0)                                   # mean 3 s between arrivals
    return trace, history


def rows_text(rows):
    """Rows as they read back from a CSV file (every value as text)."""
    return [{k: str(v) for k, v in r.items()} for r in rows]


def check_then_write(path, rows, refs):
    """R25.3: every existing file in `refs` must hold exactly `rows`; else stop without writing.
    Then write `path` (an identical existing file is left as it is)."""
    for ref in refs:
        if os.path.exists(ref) and _read(ref) != rows_text(rows):
            raise SystemExit(f"STOP: the generated trace differs from {ref}. Job speeds or code changed; "
                             "the runs would not be comparable. Send this message to Claude.")
    if not (os.path.exists(path) and _read(path) == rows_text(rows)):
        write_csv(path, rows)


USES_RUNTIME = ("sjf", "backfill", "qssf", "pbf")


def out_name(policy, pred, seed, dry):
    """R25.4: tag only when --pred is given and the policy uses runtimes."""
    tag = f"_{pred}" if pred and policy in USES_RUNTIME else ""
    return f"sched_{policy}{tag}_seed{seed}{'_dry' if dry else ''}.csv"
