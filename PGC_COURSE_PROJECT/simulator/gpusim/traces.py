"""Helios trace ingestion (REQUIREMENTS.md R14-R16)."""
import csv
from datetime import datetime
from . import Job

_F = "%Y-%m-%d %H:%M:%S"
_ts = lambda s: datetime.strptime(s, _F).timestamp()


def load_helios(path, vc=None, start=None, end=None):
    t0, t1 = (_ts(start) if start else None), (_ts(end) if end else None)
    kept, info = [], {"cpu_only": 0, "no_run": 0, "real_wait": {}}
    with open(path, newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if vc and r["vc"] != vc:
                continue
            sub = _ts(r["submit_time"])
            if (t0 is not None and sub < t0) or (t1 is not None and sub >= t1):
                continue
            if int(r["gpu_num"]) < 1:
                info["cpu_only"] += 1; continue
            dur = float(r["duration"] or 0)
            if dur <= 0 or not r["start_time"]:
                info["no_run"] += 1; continue
            kept.append((sub, i, r, dur))
    if not kept:
        return [], info
    origin = t0 if t0 is not None else min(k[0] for k in kept)
    kept.sort(key=lambda k: (k[0], k[1]))
    jobs = []
    for sub, _, r, dur in kept:
        st = datetime.strptime(r["submit_time"], _F)
        feat = {"vc": r["vc"], "cpu_num": int(r["cpu_num"]), "node_num": int(r["node_num"]),
                "hour": st.hour, "weekday": st.weekday()}                       # R25: submit-time fields only
        jobs.append(Job(r["job_id"], sub - origin, int(r["gpu_num"]), dur, user=r["user"], feat=feat))   # R22
        info["real_wait"][r["job_id"]] = _ts(r["start_time"]) - sub
    return jobs, info


def cluster_for(gpu_csv, vc, date):
    with open(gpu_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["date"] == date:
                q = int(r[vc])
                if q % 8:
                    raise ValueError(f"{vc} quota {q} on {date} is not a multiple of 8")
                return q // 8, 8
    raise ValueError(f"no quota row for {date}")


def scale_arrivals(jobs, k):                     # R17
    return [Job(j.id, j.arrival / k, j.num_gpus, j.duration, j.est, j.user, j.feat) for j in jobs]
