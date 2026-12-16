"""Event-driven GPU cluster scheduling simulator. Rules: see REQUIREMENTS.md (R1-R13, v3: R11 clarified, R22-R24, v4: R25-R26,
v5: R28 online sjf/backfill, R29 qssf, v6: R30 befifo, v7: R31 qssf_be)."""
from bisect import insort
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import median
import math

EPS = 1e-9


@dataclass
class Job:                       # R2
    id: str
    arrival: float
    num_gpus: int
    duration: float
    est: float = None
    user: str = None             # R22
    feat: dict = None            # R25: fields known at submission only

    def __post_init__(self):
        if self.est is None:
            self.est = self.duration


@dataclass
class Rec:                       # R12
    start: float
    end: float = None
    wait: float = None
    jct: float = None
    gpus: list = field(default_factory=list)
    pred: float = None           # R24
    reserved: float = None
    head_delay: float = None


def _med_sorted(x):
    n = len(x)
    return x[n // 2] if n % 2 else (x[n // 2 - 1] + x[n // 2]) / 2


class Predictor:                 # R18 (same rules as lab_dual/predictor.py, indexed for large traces)
    def __init__(self, history, default):
        self.default, self.last = default, defaultdict(list)
        self.by_n, self.all = defaultdict(list), []
        for u, n, r in history:
            self.add(u, n, r)

    def add(self, user, n, runtime):
        last = self.last[(user, n)]
        last.append(runtime)
        if len(last) > 5:
            del last[0]
        insort(self.by_n[n], runtime)
        insort(self.all, runtime)

    def predict(self, user, n):
        if self.last.get((user, n)):
            return median(self.last[(user, n)])
        if self.by_n.get(n):
            return _med_sorted(self.by_n[n])
        if self.all:
            return _med_sorted(self.all)
        return self.default


@dataclass
class Result:
    jobs: dict
    rejected: list
    metrics: dict


def simulate(jobs, servers=1, gpus_per_server=1, slots_per_gpu=1, policy="fifo",
             placement="best_fit", slowdown=None, startup_s=0.0,
             history=None, pred_default=1.0, predictor=None, online=False):
    S, G, K = servers, gpus_per_server, slots_per_gpu
    slowdown = slowdown or {1: 1.0}
    gpus_all = [(s, g) for s in range(S) for g in range(G)]
    load = {x: 0 for x in gpus_all}          # slots in use per GPU (starting + computing jobs)
    order = {j.id: i for i, j in enumerate(jobs)}

    def valid(j):                            # R4
        n = j.num_gpus
        return 1 <= n <= G or (n % G == 0 and n // G <= S)

    rejected = [j.id for j in jobs if not valid(j)]
    pending = sorted((j for j in jobs if valid(j)), key=lambda j: (j.arrival, order[j.id]))
    queue, running, recs = [], {}, {}
    pbf = policy == "pbf"
    usep = pbf or policy in ("qssf", "qssf_be") or (online and policy in ("sjf", "backfill"))   # R28/R29/R31: runs that predict
    ext = usep and predictor is not None                                      # R26
    if usep and not ext:
        predictor = Predictor(list(history or []), pred_default)
    preds, reserved = {}, {}

    def plen(j):                             # predicted runtime incl. start-up (R11 clarified, R23.3)
        return preds[j.id] if usep else startup_s + j.est

    def place(j, ld):                        # R4, R5
        n = j.num_gpus
        if n <= G:
            cands = []
            for s in range(S):
                free = [g for g in range(G) if ld[(s, g)] < K]
                if len(free) >= n:
                    key = sum(K - ld[(s, g)] for g in range(G)) if placement == "best_fit" else 0
                    cands.append((key, s, free))
            if not cands:
                return None
            _, s, free = min(cands, key=lambda c: (c[0], c[1]))
            return [(s, g) for g in sorted(free, key=lambda g: (ld[(s, g)], g))[:n]]
        whole = [s for s in range(S) if all(ld[(s, g)] == 0 for g in range(G))]
        if len(whole) < n // G:
            return None
        return [(s, g) for s in whole[:n // G] for g in range(G)]

    def start(j, gp, t):
        for x in gp:
            load[x] += 1
        running[j.id] = {"job": j, "gpus": gp, "rs": startup_s, "rw": j.duration}
        recs[j.id] = Rec(start=t, gpus=gp)

    def rates():                             # R7
        comp = {x: 0 for x in gpus_all}
        for r in running.values():
            if r["rs"] <= EPS:
                for x in r["gpus"]:
                    comp[x] += 1
        out = {}
        for jid, r in running.items():
            m = max(comp[x] for x in r["gpus"])
            out[jid] = 1.0 / slowdown[m] if r["rs"] <= EPS else None
        return out, comp

    def shadow(head, t):                     # R11/R23.3: earliest predicted end at which head fits
        ends = sorted((recs[k].start + plen(r["job"]), k) for k, r in running.items())
        ld = dict(load)
        for e, k in ends:
            for x in running[k]["gpus"]:
                ld[x] -= 1
            if place(head, ld):
                return e
        return math.inf

    def schedule(t):                         # R9, R10, R11
        if policy == "sjf":
            queue.sort(key=lambda j: (preds[j.id] if usep else j.est, j.arrival, order[j.id]))   # R28.2
        elif policy in ("pbf", "qssf", "qssf_be"):      # R19 / R29 / R31: predicted GPU time
            queue.sort(key=lambda j: (j.num_gpus * preds[j.id], j.arrival, order[j.id]))
        while queue:
            gp = place(queue[0], load)
            if gp:
                start(queue.pop(0), gp, t)
                continue
            if policy in ("befifo", "qssf_be"):   # R30/R31: BestEffort fill; later jobs that fit start now,
                for j in queue[1:]:          # in queue order, no reservation
                    gp = place(j, load)
                    if gp:
                        queue.remove(j)
                        start(j, gp, t)
                return
            if policy not in ("backfill", "pbf"):
                return
            sh = shadow(queue[0], t)
            if sh != math.inf:               # R24: first reservation only
                reserved.setdefault(queue[0].id, sh)
            for j in queue[1:]:
                gp = place(j, load)
                if gp and t + plen(j) <= sh + EPS:
                    queue.remove(j)
                    start(j, gp, t)
                    break
            else:
                return

    busy = frag = 0.0
    t = pending[0].arrival if pending else 0.0
    while pending or queue or running:
        while pending and pending[0].arrival <= t + EPS:      # R8: arrivals after finishes
            j = pending.pop(0)
            if usep:                                          # R23.1 / R28.1: predict at queue entry
                preds[j.id] = predictor.predict(j) if ext else predictor.predict(j.user, j.num_gpus)
            queue.append(j)
        schedule(t)
        rt, comp = rates()
        steps = [pending[0].arrival - t] if pending else []
        for k, r in running.items():
            steps.append(r["rs"] if r["rs"] > EPS else r["rw"] / rt[k])
        if not steps:
            break
        dt = max(0.0, min(steps))
        busy += dt * sum(1 for x in gpus_all if comp[x] > 0)                  # R13 utilization
        nfree = sum(1 for x in gpus_all if load[x] < K)
        if any(j.num_gpus <= nfree and place(j, load) is None for j in queue):
            frag += dt * nfree                                                 # R13 fragmentation
        for k, r in running.items():
            if r["rs"] > EPS:
                r["rs"] -= dt
            else:
                r["rw"] -= dt * rt[k]
        t += dt
        for k in [k for k, r in running.items() if r["rs"] <= EPS and r["rw"] <= EPS]:
            r = running.pop(k)
            for x in r["gpus"]:
                load[x] -= 1
            rec, j = recs[k], r["job"]
            rec.start, rec.end = round(rec.start, 9), round(t, 9)
            rec.wait, rec.jct = round(rec.start - j.arrival, 9), round(rec.end - j.arrival, 9)
            rec.pred = preds.get(k)
            if k in reserved:                                 # R24
                rec.reserved = round(reserved[k], 9)
                rec.head_delay = round(max(0.0, rec.start - reserved[k]), 9)
            if usep:                                          # R23.1 / R28.1: learn from finished jobs
                if ext:
                    predictor.add(j, rec.end - rec.start)
                else:
                    predictor.add(j.user, j.num_gpus, rec.end - rec.start)

    done = [j for j in jobs if j.id in recs]
    m = {}
    if done:
        mk = max(recs[j.id].end for j in done) - min(j.arrival for j in done)
        sl = [recs[j.id].jct / j.duration for j in done if j.duration > 0]
        m = {"avg_jct": sum(recs[j.id].jct for j in done) / len(done),
             "avg_wait": sum(recs[j.id].wait for j in done) / len(done),
             "makespan": mk,
             "utilization": busy / (S * G * mk) if mk > 0 else 0.0,
             "frag_gpu_s": frag,
             "head_delayed": sum(1 for j in done if (recs[j.id].head_delay or 0) > EPS),
             "jain": sum(sl) ** 2 / (len(sl) * sum(x * x for x in sl)) if sl else 1.0}
    return Result(recs, rejected, m)
