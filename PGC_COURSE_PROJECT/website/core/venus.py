"""Venus replay (REQUIREMENTS.md section 2a, H1-H8): one real September 2020 day of one Helios Venus VC.
Build the data file once from website/:  python -m core.venus"""
import csv
import gzip
from collections import defaultdict
from functools import lru_cache

from core.paths import ROOT, WEB, Job, simulate
from gpusim.traces import _ts

RAW = ROOT / "traces" / "helios_raw" / "data" / "Venus"
DATA = WEB / "data" / "venus_sep2020.csv.gz"
QUOTA_DATE = "2020-09-01"                      # H2: same quota day as E14
MONTH = "2020-09"
FIELDS = ("row", "job_id", "user", "vc", "gpu_num", "submit_time", "start_time", "duration")


def build():
    """H1: same filter as gpusim.traces.load_helios; keeps the raw row index for its tie order."""
    q = next(r for r in csv.DictReader(open(RAW / "cluster_gpu_number.csv", newline="")) if r["date"] == QUOTA_DATE)
    n = 0
    with gzip.open(DATA, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(("quota",) + tuple(f"{v}={q[v]}" for v in q if v not in ("date", "total")))
        w.writerow(FIELDS)
        for i, r in enumerate(csv.DictReader(open(RAW / "cluster_log.csv", newline=""))):
            if not r["submit_time"].startswith(MONTH) or int(r["gpu_num"]) < 1:
                continue
            if float(r["duration"] or 0) <= 0 or not r["start_time"]:
                continue
            w.writerow((i, r["job_id"], r["user"], r["vc"], r["gpu_num"], r["submit_time"], r["start_time"], r["duration"]))
            n += 1
    return n


@lru_cache(None)
def _load():
    """Read once: (quota per VC, {day: {vc: [row, ...]}})."""
    with gzip.open(DATA, "rt", newline="") as f:
        rd = csv.reader(f)
        quota = {k: int(v or 0) for k, v in (x.split("=") for x in next(rd)[1:])}
        head = next(rd)
        days = defaultdict(lambda: defaultdict(list))
        for row in rd:
            r = dict(zip(head, row))
            days[r["submit_time"][:10]][r["vc"]].append(r)
    return quota, {d: dict(v) for d, v in days.items()}


def quota(vc):
    return _load()[0].get(vc, 0)


def days():
    """H3: every day with its job count per usable VC (quota >= 8)."""
    _, d = _load()
    return [{"day": day, "vcs": {vc: len(rows) for vc, rows in sorted(v.items()) if quota(vc) >= 8}}
            for day, v in sorted(d.items())]


def jobs(day, vc):
    """Jobs of one VC submitted on `day`; arrival in seconds from the day's midnight (as load_helios)."""
    rows = sorted(_load()[1].get(day, {}).get(vc, []), key=lambda r: (_ts(r["submit_time"]), int(r["row"])))
    t0 = _ts(day + " 00:00:00")
    return [Job(r["job_id"], _ts(r["submit_time"]) - t0, int(r["gpu_num"]), float(r["duration"]), user=r["user"])
            for r in rows], {r["job_id"]: _ts(r["start_time"]) - _ts(r["submit_time"]) for r in rows}


def replay(day, vc, policy):
    """H4: run the real simulator on one VC-day. SJF/backfill/PBF use predicted run times (H7c)."""
    js, real_wait = jobs(day, vc)
    servers = quota(vc) // 8
    res = simulate(js, servers=servers, gpus_per_server=8, policy=policy, online=True)
    recs = []
    for j in js:
        if j.id in res.rejected:
            continue
        r = res.jobs[j.id]
        recs.append({"id": j.id, "user": j.user, "arrival": j.arrival, "start": r.start, "end": r.end,
                     "ngpu": j.num_gpus, "gpus": sorted(s * 8 + g for s, g in r.gpus), "dur": j.duration,
                     "wait": r.start - j.arrival, "jct": r.end - j.arrival, "real_wait": real_wait[j.id]})
    n = len(recs) or 1
    return {"day": day, "vc": vc, "policy": policy, "n_gpus": servers * 8, "records": recs,
            "rejected": [{"id": i, "ngpu": next(j.num_gpus for j in js if j.id == i)} for i in res.rejected],
            "means": {"jct": sum(r["jct"] for r in recs) / n, "wait": sum(r["wait"] for r in recs) / n,
                      "real_wait": sum(r["real_wait"] for r in recs) / n}}


if __name__ == "__main__":
    print("rows written:", build(), "->", DATA)
