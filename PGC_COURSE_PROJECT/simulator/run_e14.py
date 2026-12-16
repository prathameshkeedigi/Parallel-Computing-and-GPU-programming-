"""E14 (REQUIREMENTS.md v7): four test months (Jun-Sep 2020, Helios Venus). For test month M, PBF and qssf_be are tuned
on M-1 (model trained on jobs that ended before M-1 starts), retrained on jobs that ended before M, and run on M once.
Test runs: FIFO, backfill (exact runtime, upper bound), befifo (Kueue-style), PBF, qssf_be. Same per-VC queues, quotas,
filters and grid as E12 (helpers imported from run_e12.py; E12/E13 files are not written).
Output: printed (tee to e14_run_log.txt), e14_tuning.csv, e14_results.csv, e14_jobs.csv.gz (per-job JCT of test runs).
Decision rule and bootstrap: e14_stats.py."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv, gzip, sys, time, statistics as st
from functools import lru_cache
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gpusim import simulate
from gpusim.traces import load_helios
from gpusim.gbdt import QSSFPredictor
from run_e12 import D, log, train_rows, metrics, write, GRID_Q, GRID_LAM

START = {"may": "2020-05-01 00:00:00", "jun": "2020-06-01 00:00:00", "jul": "2020-07-01 00:00:00",
         "aug": "2020-08-01 00:00:00", "sep": "2020-09-01 00:00:00", "oct": "2020-10-01 00:00:00"}
NEXT = {"may": "jun", "jun": "jul", "jul": "aug", "aug": "sep", "sep": "oct"}
PREV = {"jun": "may", "jul": "jun", "aug": "jul", "sep": "aug"}
TEST = ("jun", "jul", "aug", "sep")
TUNED = ("pbf", "qssf_be")
NAME = {"fifo": "FIFO", "backfill": "Backfill (exact runtime, upper bound)", "befifo": "Kueue-style BestEffortFIFO",
        "pbf": "PBF", "qssf_be": "Predicted order + BestEffort fill (qssf_be)"}
WORKERS = 8
BIG = 8


@lru_cache(None)
def month(m):
    """Per-VC (vc, jobs, cluster kwargs) for month m; quota of its first day; VCs with quota < 8 skipped (as E12)."""
    start, end = START[m], START[NEXT[m]]
    q = next(r for r in csv.DictReader(open(D + "cluster_gpu_number.csv")) if r["date"] == start[:10])
    out = []
    for vc in sorted({r["vc"] for r in log()}):
        jobs, _ = load_helios(D + "cluster_log.csv", vc=vc, start=start, end=end)
        quota = int(q.get(vc, 0) or 0)
        if jobs and quota >= 8:
            out.append((vc, jobs, dict(servers=quota // 8, gpus_per_server=8)))
    return out


@lru_cache(None)
def model(m, q):                          # training data: submitted from 2020-04-01, ended before month m starts
    return QSSFPredictor(train_rows(START[m]), q=q, lam=0.5, seed=0)


def run(task):
    """task = (stage, sim_month, policy, q, lam). Returns (task, metrics, per-job rows or None, secs)."""
    stage, m, pol, q, lam = task
    t = time.time()
    recs, ng, vcs = {}, {}, {}
    for vc, jobs, kw in month(m):
        p = None
        if pol in TUNED:
            p = model(m, q).clone(); p.lam = lam
        r = simulate(jobs, policy=pol, predictor=p, online=pol in TUNED, **kw)
        recs.update(r.jobs)
        for j in jobs:
            if j.id in r.jobs:
                ng[j.id], vcs[j.id] = j.num_gpus, vc
    mt = metrics(recs, ng)
    big = [recs[k].wait for k in recs if ng[k] >= BIG]
    mt.update({"big_jobs": len(big), "wait_big_s": round(st.mean(big)),
               "p99_wait_big_s": round(sorted(big)[int(0.99 * (len(big) - 1))]),
               "max_wait_s": round(max(r.wait for r in recs.values()))})
    rows = [(k, vcs[k], ng[k], round(recs[k].jct, 3)) for k in sorted(recs)] if stage == "test" else None
    return task, mt, rows, round(time.time() - t, 1)


def pool_map(pool, tasks, t0):
    out = []
    for task, mt, rows, s in pool.imap_unordered(run, tasks):
        out.append((task, mt, rows, s))
        print(f"[{time.time() - t0:.0f} s] {task} {mt['avg_jct_s']} s avg JCT (run took {s} s)", flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    with Pool(WORKERS) as pool:
        # ---------- 1. tune each test month's settings on the month before ----------
        tasks = [("tune", PREV[M], pol, q, lam) for M in TEST for pol in TUNED for q in GRID_Q for lam in GRID_LAM]
        res = pool_map(pool, tasks, t0)
        best = {}
        for (_, tm, pol, q, lam), mt, _, _ in res:
            key = (mt["avg_jct_s"], q, -lam)
            if (tm, pol) not in best or key < best[(tm, pol)][0]:
                best[(tm, pol)] = (key, q, lam)
        tune = sorted(({"tune_month": tm, "for_test_month": NEXT[tm], "policy": NAME[pol], "q": q, "lam": lam, **mt,
                        "chosen": (q, lam) == best[(tm, pol)][1:], "task_s": s}
                       for (_, tm, pol, q, lam), mt, _, s in res),
                      key=lambda r: (r["for_test_month"], r["policy"], r["q"], r["lam"]))
        write("e14_tuning.csv", tune)
        for (tm, pol), b in sorted(best.items()):
            print(f"chosen on {tm} for {NEXT[tm]}: {NAME[pol]} q={b[1]} lam={b[2]}", flush=True)

        # ---------- 2. test each month once ----------
        tasks = []
        for M in TEST:
            tasks += [("test", M, pol, "-", "-") for pol in ("fifo", "backfill", "befifo")]
            tasks += [("test", M, pol, best[(PREV[M], pol)][1], best[(PREV[M], pol)][2]) for pol in TUNED]
        res = pool_map(pool, tasks, t0)

    order = {t: i for i, t in enumerate(tasks)}
    res.sort(key=lambda x: order[x[0]])
    for M in TEST:
        assert len({mt["jobs"] for t, mt, _, _ in res if t[1] == M}) == 1, M     # same jobs for every run of a month
    out = [{"test_month": M, "run": NAME[pol], "q": q, "lam": lam, **mt, "task_s": s} for (_, M, pol, q, lam), mt, _, s in res]
    write("e14_results.csv", out)
    with gzip.open(os.path.join(HERE, "e14_jobs.csv.gz"), "wt", newline="") as f:
        w = csv.writer(f); w.writerow(["test_month", "policy", "job_id", "vc", "num_gpus", "jct_s"])
        for (_, M, pol, _, _), _, rows, _ in res:
            w.writerows((M, pol, *r) for r in rows)
    for r in out:
        print(r)
    sep_pbf = next(r for r in out if r["test_month"] == "sep" and r["run"] == "PBF")
    print(f"September PBF: q={sep_pbf['q']} lam={sep_pbf['lam']} avg JCT {sep_pbf['avg_jct_s']} s "
          f"(E12/E13: q=0.75 lam=0.0, 21983 s)")
    print(f"done in {time.time() - t0:.0f} s with {WORKERS} workers")
