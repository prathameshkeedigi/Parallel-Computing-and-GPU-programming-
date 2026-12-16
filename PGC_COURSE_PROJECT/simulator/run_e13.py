"""E13 (REQUIREMENTS.md v6): Kueue-style BestEffortFIFO (R30) on Helios Venus, September 2020, beside E12's rows.
Same per-VC jobs, quotas and data loading as E12 (functions imported from run_e12.py; E12 files are not written).
PBF and QSSF use the settings E12 chose on August (q 0.75, lambda 0): no new tuning, September is not used for choices.
Adds starvation metrics (jobs with >= 8 GPUs, maximum wait) and checks the shared rows against e12_results_sep.csv.
Output: printed (tee to e13_run_log.txt), e13_results_sep.csv."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import csv, sys, time, statistics as st
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gpusim import simulate
from run_e12 import month, model, metrics, write

BIG = 8                                    # "big job" = 8 or more GPUs (one full server); our choice
TASKS = [("FIFO", "fifo", None), ("Backfill (exact runtime, upper bound)", "backfill", None),
         ("Kueue-style BestEffortFIFO", "befifo", None),
         ("PBF", "pbf", (0.75, 0.0)), ("QSSF", "qssf", (0.75, 0.0))]
E12_NAME = {"FIFO": ("FIFO", "exact"), "Backfill (exact runtime, upper bound)": ("Backfill (exact runtime, upper bound)", "exact"),
            "PBF": ("PBF", "GBDT q=0.75"), "QSSF": ("QSSF", "GBDT q=0.75")}


def p99(x):
    x = sorted(x)
    return round(x[int(0.99 * (len(x) - 1))])        # same index rule as run_e12.metrics


def run(task):
    name, pol, gb = task
    t = time.time()
    recs, ng = {}, {}
    for _, jobs, kw in month("sep"):
        p = None
        if gb:
            p = model("sep", gb[0]).clone(); p.lam = gb[1]
        r = simulate(jobs, policy=pol, predictor=p, online=gb is not None, **kw)
        recs.update(r.jobs)
        ng.update({j.id: j.num_gpus for j in jobs if j.id in r.jobs})
    m = metrics(recs, ng)
    big = [recs[k].wait for k in recs if ng[k] >= BIG]
    m.update({"big_jobs": len(big), "wait_big_s": round(st.mean(big)), "p99_wait_big_s": p99(big),
              "max_wait_s": round(max(r.wait for r in recs.values()))})
    return task, m, round(time.time() - t, 1)


if __name__ == "__main__":
    t0 = time.time()
    with Pool(len(TASKS)) as pool:
        res = []
        for task, m, s in pool.imap_unordered(run, TASKS):
            res.append((task, m, s))
            print(f"[{time.time() - t0:.0f} s] {task[0]}: {m['avg_jct_s']} s avg JCT (run took {s} s)", flush=True)
    assert len({m["jobs"] for _, m, _ in res}) == 1                    # every run measured on the same jobs
    order = {t: i for i, t in enumerate(TASKS)}
    out = [{"run": t[0], "predictor": f"GBDT q={t[2][0]}" if t[2] else ("none" if t[1] == "befifo" else "exact"),
            "lam": t[2][1] if t[2] else "-", **m, "task_s": s} for t, m, s in sorted(res, key=lambda x: order[x[0]])]
    write("e13_results_sep.csv", out)
    for r in out:
        print(r)
    # consistency check against E12 (same jobs, same code paths for these four runs)
    e12 = {(r["run"], r["predictor"]): r for r in csv.DictReader(open(os.path.join(HERE, "e12_results_sep.csv")))}
    cols = ["jobs", "avg_jct_s", "avg_wait_s", "wait_1gpu_s", "wait_multi_s", "queued_jobs", "p99_wait_s"]
    for r in out:
        if r["run"] in E12_NAME:
            old = e12[E12_NAME[r["run"]]]
            same = all(str(r[c]) == old[c] for c in cols)
            print(f"E12 check {r['run']}: {'equal' if same else 'DIFFERENT'}", flush=True)
            assert same, (r, old)
    print(f"done in {time.time() - t0:.0f} s with {len(TASKS)} workers")
