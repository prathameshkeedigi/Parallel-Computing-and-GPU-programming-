"""Tests for REQUIREMENTS.md v4 (R25-R27), written before the code.
Hand-worked expected values are in the comments. GBDT outputs cannot be computed by hand: only properties are tested."""
import math
import random
import pytest
from gpusim import Job, simulate
from gpusim.traces import load_helios

HDR = "job_id,user,vc,gpu_num,cpu_num,node_num,state,submit_time,start_time,end_time,duration,queue\n"
LEAK = {"state", "start_time", "end_time", "duration", "queue"}


# ---------- R25 job features, no leakage ----------
def test_R25_feat_has_submit_fields_only(tmp_path):
    p = tmp_path / "log.csv"
    # 2020-09-02 is a Wednesday -> weekday 2; submitted 13:05 -> hour 13
    p.write_text(HDR + "1,uA,vcX,2,12,1,COMPLETED,2020-09-02 13:05:00,2020-09-02 13:06:00,2020-09-02 14:06:00,3600,60\n")
    jobs, _ = load_helios(str(p))
    f = jobs[0].feat
    assert f == {"vc": "vcX", "cpu_num": 12, "node_num": 1, "hour": 13, "weekday": 2}
    assert not (LEAK & set(f))


def test_R25_feat_default_none():
    assert Job("a", 0, 1, 1).feat is None


# ---------- R26 pluggable predictor ----------
class Fake:
    """Predicts a fixed value per job id; records calls."""
    def __init__(self, table):
        self.table, self.added, self.asked = table, [], []

    def predict(self, job):
        self.asked.append(job.id)
        return self.table[job.id]

    def add(self, job, runtime):
        self.added.append((job.id, runtime))


def test_R26_predictor_replaces_R18_and_learns_at_finish():
    # 1 GPU. A (0 s, runs 5). B (1 s, 2 s), C (1 s, 3 s) wait. Fake preds: B=10, C=1 -> C first (GPU time 1 < 10).
    # A 0-5, C 5-8, B 8-10. add() called with end-start: A 5, C 3, B 2, in finish order.
    f = Fake({"A": 4.0, "B": 10.0, "C": 1.0})
    jobs = [Job("A", 0, 1, 5, user="u"), Job("B", 1, 1, 2, user="u"), Job("C", 1, 1, 3, user="u")]
    r = simulate(jobs, policy="pbf", predictor=f, history=[("u", 1, 999)], pred_default=77)
    assert [r.jobs[k].pred for k in "ABC"] == [4.0, 10.0, 1.0]       # history / pred_default ignored
    assert (r.jobs["C"].start, r.jobs["B"].start) == (5, 8)
    assert f.added == [("A", 5), ("C", 3), ("B", 2)]
    assert sorted(f.asked) == ["A", "B", "C"]                          # one call per job, at queue entry


def test_R26_other_policies_ignore_predictor():
    jobs = [Job("A", 0, 1, 5), Job("B", 1, 1, 2), Job("C", 1, 1, 3)]
    f = Fake({"A": 1, "B": 1, "C": 1})
    for pol in ("fifo", "sjf", "backfill"):
        a = simulate(jobs, policy=pol, predictor=f)
        b = simulate(jobs, policy=pol)
        assert {k: (x.start, x.end) for k, x in a.jobs.items()} == {k: (x.start, x.end) for k, x in b.jobs.items()}
    assert f.asked == [] and f.added == []


# ---------- R27 QSSFPredictor ----------
try:
    from gpusim import gbdt
except ImportError:          # red step: module not written yet -> R27 tests fail, not skip
    gbdt = None


def row(user, n, dur, sub, vc="v1", cpu=4, node=1, hour=10, wd=1, end=None):
    return {"user": user, "num_gpus": n, "vc": vc, "cpu_num": cpu, "node_num": node, "hour": hour, "weekday": wd,
            "submit_ts": sub, "end_ts": sub + dur if end is None else end, "duration": dur}


def job(user, n, vc="v1", cpu=4, node=1, hour=10, wd=1):
    return Job("x", 0, n, 1, user=user, feat={"vc": vc, "cpu_num": cpu, "node_num": node, "hour": hour, "weekday": wd})


ROWS = [row("u", 1, d, i * 100) for i, d in enumerate([1, 2, 3, 4, 5, 100])] + [row("w", 2, 6, 1000), row("w", 2, 8, 2000)]


def test_R27_rolling_median_and_quantile():
    # lam = 1 -> prediction = P_R only.
    # u,1 last 5 (end order) = 2,3,4,5,100 -> median 4; q=0.75 nearest rank: ceil(3.75)-1 = 3 -> sorted[3] = 5
    assert gbdt.QSSFPredictor(ROWS, q=0.5, lam=1).predict(job("u", 1)) == 4
    assert gbdt.QSSFPredictor(ROWS, q=0.75, lam=1).predict(job("u", 1)) == 5


def test_R27_rolling_fallbacks():
    p = gbdt.QSSFPredictor(ROWS, q=0.5, lam=1)
    # new user z, n=2 -> all n=2 runtimes 6,8 -> median 7
    assert p.predict(job("z", 2)) == 7
    # new user z, n=4 -> no n=4 -> all 8 runtimes 1,2,3,4,5,6,8,100 -> median (4+5)/2 = 4.5
    assert p.predict(job("z", 4)) == 4.5
    # q=0.75, n=4 -> nearest rank over 8: ceil(6)-1 = 5 -> sorted[5] = 6
    assert gbdt.QSSFPredictor(ROWS, q=0.75, lam=1).predict(job("z", 4)) == 6


def test_R27_rolling_history_in_end_order_and_add():
    # u,1 rows: durations 1..6 but row with dur 1 ends last -> end order 2,3,4,5,6,1 -> last 5 = 3,4,5,6,1 -> median 4
    rows = [row("u", 1, d, 0, end=(1000 if d == 1 else d)) for d in range(1, 7)]
    p = gbdt.QSSFPredictor(rows, lam=1)
    assert p.predict(job("u", 1)) == 4
    p.add(job("u", 1), 50)                     # last 5 = 4,5,6,1,50 -> median 5
    assert p.predict(job("u", 1)) == 5


def test_R27_clone_has_own_rolling_history():
    p = gbdt.QSSFPredictor(ROWS, lam=1)
    c = p.clone()
    c.add(job("u", 1), 1000); c.add(job("u", 1), 1000); c.add(job("u", 1), 1000)   # last5 = 5,100,1000,1000,1000
    assert c.predict(job("u", 1)) == 1000
    assert p.predict(job("u", 1)) == 4                                         # original unchanged


def _synthetic(seed=1, n=600):
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        vc = rnd.choice(["fast", "slow"])
        base = 60 if vc == "fast" else 6000                       # strong VC effect: 100x
        d = base * math.exp(rnd.gauss(0, 0.5))
        rows.append(row(f"u{rnd.randrange(30)}", rnd.choice([1, 2, 8]), d, i * 10, vc=vc, end=i * 10 + 1))
    return rows


def test_R27_gbdt_learns_strong_feature_positive_deterministic():
    rows = _synthetic()
    a = gbdt.QSSFPredictor(rows, lam=0, seed=0)
    b = gbdt.QSSFPredictor(rows, lam=0, seed=0)
    pf, ps = a.predict(job("u1", 1, vc="fast")), a.predict(job("u1", 1, vc="slow"))
    assert 30 <= pf <= 120 and 3000 <= ps <= 12000                # within 2x of the true medians 60 / 6000
    assert pf == b.predict(job("u1", 1, vc="fast"))                # deterministic
    for j in (job("nobody", 3, vc="never-seen"), Job("y", 0, 1, 1, user="q")):   # unseen values, missing feat
        v = a.predict(j)
        assert v > 0 and math.isfinite(v)


def test_R27_cautious_predicts_longer_on_average():
    rows = _synthetic(seed=2)
    lo, hi = gbdt.QSSFPredictor(rows, q=0.5, lam=0), gbdt.QSSFPredictor(rows, q=0.75, lam=0)
    probe = [job(f"u{i}", 1, vc=v) for i in range(10) for v in ("fast", "slow")]
    assert sum(hi.predict(j) for j in probe) > sum(lo.predict(j) for j in probe)


def test_R27_mix_is_weighted_sum():
    rows = _synthetic(seed=3)
    pr, pm = gbdt.QSSFPredictor(rows, lam=1), gbdt.QSSFPredictor(rows, lam=0)
    mix = gbdt.QSSFPredictor(rows, lam=0.5)
    j = job("u3", 2, vc="slow")
    assert mix.predict(j) == pytest.approx(0.5 * pr.predict(j) + 0.5 * pm.predict(j))
