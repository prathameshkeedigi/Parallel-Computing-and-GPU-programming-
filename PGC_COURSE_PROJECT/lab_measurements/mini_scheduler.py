"""E3: a real mini scheduler on the lab GPU. Runs a fixed 12-job trace.
--policy fifo|sjf   --slots 1 (one job at a time) | 2 (two jobs share the GPU)
Output: results/sched_<policy>_s<slots>.csv  (submit, start, end, wait, JCT per job)"""
import argparse, csv, os, time
from common import job_cmd, start, finish, write_csv, RES

ap = argparse.ArgumentParser()
ap.add_argument("--policy", choices=["fifo", "sjf"], default="fifo")
ap.add_argument("--slots", type=int, default=1)
ap.add_argument("--dry", action="store_true")
ap.add_argument("--seed", type=int, default=0, help="0 = fixed 12-job trace; >0 = random trace with this seed")
ap.add_argument("--njobs", type=int, default=40)
a = ap.parse_args()

# fixed trace: (job id, arrival offset s, model, batch, iters) -- same trace is replayed later in the simulator
TRACE = [("J01", 0, "transformer", 64, 1500), ("J02", 2, "mlp", 128, 400), ("J03", 4, "cnn", 64, 800),
         ("J04", 6, "lstm", 64, 300), ("J05", 10, "cnn", 32, 1200), ("J06", 12, "mlp", 32, 200),
         ("J07", 15, "transformer", 32, 600), ("J08", 18, "lstm", 128, 900), ("J09", 22, "cnn", 128, 300),
         ("J10", 25, "mlp", 128, 1000), ("J11", 28, "transformer", 64, 300), ("J12", 30, "lstm", 32, 500)]

if a.seed > 0:  # random trace, same seed -> same trace (replayable in the simulator)
    import random
    rng = random.Random(a.seed)
    prof = {}
    for r in csv.DictReader(open(os.path.join(RES, "profile.csv"))):
        prof.setdefault((r["model"], int(r["batch"])), []).append(float(r["ms_per_iter"]))
    combos = sorted(prof)
    TRACE, t = [], 0.0
    for i in range(a.njobs):
        m, b = rng.choice(combos)
        target_s = rng.choices([0.5, 1, 2, 4], [0.4, 0.3, 0.2, 0.1])[0]  # many short, few long jobs
        ms = sum(prof[(m, b)]) / len(prof[(m, b)])
        TRACE.append((f"J{i+1:02d}", round(t, 2), m, b, max(10, int(target_s * 1000 / ms))))
        t += rng.expovariate(1 / 3.0)  # mean 3 s between arrivals -> queue builds up
    tag = f"_seed{a.seed}"
    write_csv(os.path.join(RES, f"trace{tag}.csv"),
              [dict(zip(["job", "arrival_s", "model", "batch", "iters"], j)) for j in TRACE])
else:
    tag = ""

# runtime estimate for SJF = iters x ms/iter from profile.csv (alone); fallback = iters
est_ms = {}
pf = os.path.join(RES, "profile.csv")
if os.path.exists(pf):
    for r in csv.DictReader(open(pf)):
        est_ms.setdefault((r["model"], int(r["batch"])), []).append(float(r["ms_per_iter"]))
def est(j):
    v = est_ms.get((j[2], j[3]))
    return j[4] * (sum(v) / len(v) if v else 1.0)
print("estimates from", pf if est_ms else "iters only (no profile.csv)")

t0 = time.time()
pending, running, rows = list(TRACE), {}, []
queue = []
while pending or queue or running:
    now = time.time() - t0
    while pending and pending[0][1] <= now:
        queue.append(pending.pop(0))
    for jid, (p, j, ts) in list(running.items()):
        if p.poll() is not None:
            r = finish(p); te = time.time() - t0
            rows.append({"job": jid, "model": j[2], "batch": j[3], "iters": j[4], "submit_s": j[1],
                         "start_s": round(ts, 3), "end_s": round(te, 3), "wait_s": round(ts - j[1], 3),
                         "jct_s": round(te - j[1], 3), "ms_per_iter": r["ms_per_iter"], "est": round(est(j), 1)})
            print(rows[-1]); del running[jid]
    if a.policy == "sjf":
        queue.sort(key=est)
    while queue and len(running) < a.slots:
        j = queue.pop(0)
        running[j[0]] = (start(job_cmd(j[2], j[3], j[4], j[0], a.dry)), j, time.time() - t0)
    time.sleep(0.05)

rows.sort(key=lambda r: r["job"])
jct = [r["jct_s"] for r in rows]
print(f"policy={a.policy} slots={a.slots} avg JCT={sum(jct)/len(jct):.2f}s makespan={max(r['end_s'] for r in rows):.2f}s")
write_csv(os.path.join(RES, f"sched_{a.policy}_s{a.slots}{tag}{'_dry' if a.dry else ''}.csv"), rows)
