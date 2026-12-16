"""E12 (REQUIREMENTS.md v5): held-out tuning + online baselines + QSSF without backfill, Helios Venus.
1. Tune on August 2020: train on jobs submitted Apr 1..Jul 31 that ended before Aug 1; for each predicted policy
   (PBF, QSSF, online SJF, online backfill) pick (q, lambda) from the grid with the lowest August avg JCT
   (tie: smaller q, then larger lambda).
2. Test on September 2020 once: retrain on Apr 1..Aug 31 (ended before Sept 1) with each policy's chosen q.
Every predicted run is online: it predicts at queue entry and learns only from its own finishes (R28, R29).
Runs are independent, so they go to a multiprocessing pool (WORKERS processes, 1 math thread each).
Output: printed, e12_tuning_aug.csv, e12_results_sep.csv (task_s = wall time of each run inside the pool)."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # 1 thread per process (set before numpy/sklearn load): no oversubscription,
                                                # and the same thread count everywhere, so every process trains the same model
import csv, sys, time, statistics as st
from datetime import datetime
from functools import lru_cache
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gpusim import simulate
from gpusim.traces import load_helios
from gpusim.gbdt import QSSFPredictor

GRID_Q = (0.5, 0.75, 0.9)                 # fixed before the run (our choice)
GRID_LAM = (0.0, 0.5, 1.0)                # 0 = GBDT only, 1 = rolling estimate only
POLICIES = ("pbf", "qssf", "sjf", "backfill")
NAME = {"pbf": "PBF", "qssf": "QSSF", "sjf": "SJF (online)", "backfill": "Backfill (online)"}
WORKERS = 8                               # physical cores of the laptop (16 logical); our choice
MONTH = {"aug": ("2020-08-01 00:00:00", "2020-09-01 00:00:00"),
         "sep": ("2020-09-01 00:00:00", "2020-10-01 00:00:00")}

D = os.path.join(HERE, "..", "traces", "helios_raw", "data", "Venus") + os.sep
F = "%Y-%m-%d %H:%M:%S"; ts = lambda s: datetime.strptime(s, F).timestamp()
T0 = "2020-04-01 00:00:00"


@lru_cache(None)
def log():
    return list(csv.DictReader(open(D + "cluster_log.csv", newline="")))


@lru_cache(None)
def train_rows(t1):
    """GPU jobs submitted T0 <= submit < t1 that ran and ended before t1 (same filter as run_e11.py)."""
    rows = []
    for r in log():
        if not (T0 <= r["submit_time"] < t1) or int(r["gpu_num"]) < 1:
            continue
        dur = float(r["duration"] or 0)
        if dur <= 0 or not r["start_time"] or r["end_time"] >= t1:
            continue
        s = datetime.strptime(r["submit_time"], F)
        rows.append({"user": r["user"], "num_gpus": int(r["gpu_num"]), "vc": r["vc"], "cpu_num": int(r["cpu_num"]),
                     "node_num": int(r["node_num"]), "hour": s.hour, "weekday": s.weekday(),
                     "submit_ts": ts(r["submit_time"]), "end_ts": ts(r["end_time"]), "duration": dur})
    return rows


@lru_cache(None)
def month(m):
    """Per-VC (jobs, cluster kwargs) with the quota of the month's first day; VCs with quota < 8 skipped."""
    start, end = MONTH[m]
    q = next(r for r in csv.DictReader(open(D + "cluster_gpu_number.csv")) if r["date"] == start[:10])
    out = []
    for vc in sorted({r["vc"] for r in log()}):
        jobs, _ = load_helios(D + "cluster_log.csv", vc=vc, start=start, end=end)
        quota = int(q.get(vc, 0) or 0)
        if jobs and quota >= 8:
            out.append((vc, jobs, dict(servers=quota // 8, gpus_per_server=8)))
    return out


@lru_cache(None)
def model(m, q):                          # trained once per process; training data ends before month m starts
    return QSSFPredictor(train_rows(MONTH[m][0]), q=q, lam=0.5, seed=0)


def r18_history(m):
    return [(r["user"], r["num_gpus"], r["duration"]) for r in sorted(train_rows(MONTH[m][0]), key=lambda r: r["end_ts"])]


def run(task):
    """task = (month, policy, predictor, q, lam); predictor 'exact' | 'R18' | 'GBDT'. Returns (task, metrics, secs)."""
    m, pol, pred, q, lam = task
    t = time.time()
    recs, ng = {}, {}
    hist = r18_history(m) if pred == "R18" else None
    for _, jobs, kw in month(m):
        p = None
        if pred == "GBDT":
            p = model(m, q).clone(); p.lam = lam
        r = simulate(jobs, policy=pol, predictor=p, history=hist, online=pred != "exact", **kw)
        recs.update(r.jobs)
        ng.update({j.id: j.num_gpus for j in jobs if j.id in r.jobs})
    return task, metrics(recs, ng), round(time.time() - t, 1)


def metrics(recs, ng):
    ids = sorted(recs); w = [recs[k].wait for k in ids]
    return {"jobs": len(ids), "avg_jct_s": round(st.mean(recs[k].jct for k in ids)), "avg_wait_s": round(st.mean(w)),
            "wait_1gpu_s": round(st.mean(recs[k].wait for k in ids if ng[k] == 1)),
            "wait_multi_s": round(st.mean(recs[k].wait for k in ids if ng[k] > 1)),
            "queued_jobs": sum(x > 0 for x in w), "p99_wait_s": round(sorted(w)[int(0.99 * (len(w) - 1))])}


def write(name, rows):
    with open(os.path.join(HERE, name), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


def pool_map(pool, tasks, t0):
    out = []
    for task, m, secs in pool.imap_unordered(run, tasks):
        out.append((task, m, secs))
        print(f"[{time.time() - t0:.0f} s] {task} {m['avg_jct_s']} s avg JCT (run took {secs} s)", flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    print(f"August training rows {len(train_rows(MONTH['aug'][0]))}, VCs {len(month('aug'))}; "
          f"September training rows {len(train_rows(MONTH['sep'][0]))}, VCs {len(month('sep'))}", flush=True)
    with Pool(WORKERS) as pool:
        # ---------- 1. tune on August ----------
        tasks = [("aug", pol, "GBDT", q, lam) for q in GRID_Q for lam in GRID_LAM for pol in POLICIES]
        res = pool_map(pool, tasks, t0)
        jobs = {m["jobs"] for _, m, _ in res}
        assert len(jobs) == 1, jobs                                  # every run measured on the same jobs
        best = {}
        for (_, pol, _, q, lam), m, _ in res:
            key = (m["avg_jct_s"], q, -lam)
            if pol not in best or key < best[pol][0]:
                best[pol] = (key, q, lam)
        tune = sorted(({"policy": NAME[pol], "q": q, "lam": lam, **m, "task_s": s,
                        "chosen": (q, lam) == best[pol][1:]} for (_, pol, _, q, lam), m, s in res),
                      key=lambda r: (r["policy"], r["q"], r["lam"]))
        write("e12_tuning_aug.csv", tune)
        print("chosen on August:", {NAME[p]: {"q": b[1], "lam": b[2]} for p, b in best.items()}, flush=True)

        # ---------- 2. test on September, once ----------
        tasks = [("sep", "fifo", "exact", "-", "-"), ("sep", "sjf", "exact", "-", "-"),
                 ("sep", "backfill", "exact", "-", "-")]
        tasks += [("sep", pol, "R18", "-", "-") for pol in POLICIES]
        tasks += [("sep", pol, "GBDT", best[pol][1], best[pol][2]) for pol in POLICIES]
        res = pool_map(pool, tasks, t0)
    jobs = {m["jobs"] for _, m, _ in res}
    assert len(jobs) == 1, jobs
    order = {t: i for i, t in enumerate(tasks)}
    label = lambda pol, pred: "FIFO" if pol == "fifo" else \
        ({"sjf": "SJF", "backfill": "Backfill"}[pol] + " (exact runtime, upper bound)" if pred == "exact" else NAME[pol])
    out = [{"run": label(pol, pred), "predictor": pred if pred != "GBDT" else f"GBDT q={q}", "lam": lam, **m,
            "task_s": s} for (_, pol, pred, q, lam), m, s in sorted(res, key=lambda x: order[x[0]])]
    write("e12_results_sep.csv", out)
    for r in out:
        print(r)
    print(f"done in {time.time() - t0:.0f} s with {WORKERS} workers")
