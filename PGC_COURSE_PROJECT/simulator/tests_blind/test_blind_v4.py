"""Clean-room acceptance tests for REQUIREMENTS.md section "v4: GBDT runtime predictor for PBF"
(R25, R26, R27), written from the requirement text only (no implementation was read).

Run from the simulator folder:  python -m pytest tests_blind/test_blind_v4.py
Assumptions are listed in tests_blind/AMBIGUITIES_v4.md (referenced below as A<n>).
"""
import math

import numpy as np
import pytest

from gpusim import Job, simulate
from gpusim.traces import load_helios
from gpusim.gbdt import QSSFPredictor


# ----------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------
FEAT0 = {"vc": "v", "cpu_num": 4, "node_num": 1, "hour": 0, "weekday": 0}


def row(user, n, duration, submit_ts, end_ts=None, vc="v", cpu=4, node=1, hour=0, weekday=0):
    """One R27 train row. end_ts defaults to submit_ts + duration."""
    if end_ts is None:
        end_ts = submit_ts + duration
    return {"user": user, "num_gpus": n, "vc": vc, "cpu_num": cpu, "node_num": node,
            "hour": hour, "weekday": weekday, "submit_ts": submit_ts, "end_ts": end_ts,
            "duration": duration}


def job(jid, user, n=1, feat=None, arrival=0.0, duration=1.0):
    return Job(jid, arrival, n, duration, user=user, feat=dict(FEAT0) if feat is None else feat)


def hand_rows():
    """Small hand-checkable training set (all rows end long before any probe).

    user "a", n=1: durations 10..70; the list order is shuffled, but end_ts gives the order
    10, 20, 30, 40, 50, 60, 70 (end_ts = 1000 + duration/10 -> 1001 ... 1007).
    user "b", n=2: 100, 300, 500 (end_ts 2001, 2002, 2003).
    user "c", n=8: 1000 (end_ts 3001).
    """
    a_list_order = [70, 10, 50, 20, 60, 30, 40]
    rows = []
    for d in a_list_order:
        rows.append(row("a", 1, float(d), submit_ts=0.0, end_ts=1000.0 + d / 10))
    for k, d in enumerate([100, 300, 500]):
        rows.append(row("b", 2, float(d), submit_ts=0.0, end_ts=2001.0 + k))
    rows.append(row("c", 8, 1000.0, submit_ts=0.0, end_ts=3001.0))
    return rows


def synth_rows(n_rows=300, sigma=0.3, seed=1, vc_levels=None):
    """Noisy synthetic data with a strong vc effect (A ~ 100 s, B ~ 10,000 s by default)."""
    if vc_levels is None:
        vc_levels = {"A": 100.0, "B": 10000.0}
    rng = np.random.default_rng(seed)
    vcs = sorted(vc_levels)
    rows = []
    for i in range(n_rows):
        vc = vcs[int(rng.integers(len(vcs)))]
        dur = float(vc_levels[vc] * math.exp(rng.normal(0.0, sigma)))
        rows.append(row(f"u{int(rng.integers(8))}", 1, dur, submit_ts=50.0 * i, vc=vc,
                        hour=int(rng.integers(24)), weekday=int(rng.integers(7))))
    return rows


def probe_jobs(vc="A", count=10):
    return [job(f"p{k}", f"u{k % 8}", 1,
                {"vc": vc, "cpu_num": 4, "node_num": 1, "hour": (3 * k) % 24, "weekday": k % 7})
            for k in range(count)]


@pytest.fixture(scope="module")
def synth():
    return synth_rows()


# ----------------------------------------------------------------------------------------
# R25  Job.feat and load_helios
# ----------------------------------------------------------------------------------------
HEADER = "job_id,user,vc,gpu_num,cpu_num,node_num,state,submit_time,start_time,end_time,duration,queue\n"
# 2020-09-01 = Tuesday (weekday 1), 2020-09-06 = Sunday (6), 2020-09-07 = Monday (0).
ROWS_A = [
    # j1: submit 10:00:00 -> hour 10, Tue -> weekday 1; start 10:05 (queue 300), end 11:05 (3600 s)
    "j1,uA,vc1,1,4,1,COMPLETED,2020-09-01 10:00:00,2020-09-01 10:05:00,2020-09-01 11:05:00,3600,300",
    # j2: submit 23:59:59 Sun -> hour 23, weekday 6; starts next day (Monday) -- feat must use submit
    "j2,uB,vc2,2,8,1,COMPLETED,2020-09-06 23:59:59,2020-09-07 00:00:09,2020-09-07 00:10:09,600,10",
    # j3: submit 00:00:00 Mon -> hour 0, weekday 0
    "j3,uC,vc1,8,16,2,COMPLETED,2020-09-07 00:00:00,2020-09-07 00:00:00,2020-09-07 00:01:40,100,0",
]
# Same jobs, only post-run columns changed (start/end/duration/queue, kept consistent).
ROWS_B = [
    "j1,uA,vc1,1,4,1,COMPLETED,2020-09-01 10:00:00,2020-09-01 13:00:00,2020-09-01 13:00:50,50,10800",
    "j2,uB,vc2,2,8,1,COMPLETED,2020-09-06 23:59:59,2020-09-06 23:59:59,2020-09-07 05:00:00,18001,0",
    "j3,uC,vc1,8,16,2,COMPLETED,2020-09-07 00:00:00,2020-09-07 02:00:00,2020-09-07 02:00:07,7,7200",
]
EXPECTED_FEAT = {
    "uA": {"vc": "vc1", "cpu_num": 4, "node_num": 1, "hour": 10, "weekday": 1},
    "uB": {"vc": "vc2", "cpu_num": 8, "node_num": 1, "hour": 23, "weekday": 6},
    "uC": {"vc": "vc1", "cpu_num": 16, "node_num": 2, "hour": 0, "weekday": 0},
}
FORBIDDEN = ("state", "start_time", "end_time", "duration", "queue")


def _load(tmp_path, rows, name="h.csv"):
    p = tmp_path / name
    p.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    jobs, _info = load_helios(str(p))
    return {j.user: j for j in jobs}   # A2: jobs matched by user (one row per user)


def test_r25_job_feat_defaults_to_none():
    j = Job(1, 0.0, 1, 5.0)
    assert j.feat is None
    j2 = Job(2, 0.0, 1, 5.0, feat={"vc": "x"})
    assert j2.feat == {"vc": "x"}


def test_r25_load_helios_fills_submission_features(tmp_path):
    by_user = _load(tmp_path, ROWS_A)
    assert set(by_user) == {"uA", "uB", "uC"}
    for user, exp in EXPECTED_FEAT.items():
        feat = by_user[user].feat
        assert isinstance(feat, dict)
        for key, val in exp.items():
            assert feat[key] == val, (user, key)
        assert isinstance(feat["vc"], str)
        for key in ("cpu_num", "node_num", "hour", "weekday"):
            assert isinstance(feat[key], (int, np.integer)) and not isinstance(feat[key], bool), key
        assert 0 <= feat["hour"] <= 23 and 0 <= feat["weekday"] <= 6


def test_r25_feat_has_no_post_run_fields(tmp_path):
    by_user = _load(tmp_path, ROWS_A)
    for user, j in by_user.items():
        for key in FORBIDDEN:
            assert key not in j.feat, (user, key)


def test_r25_feat_independent_of_post_run_columns(tmp_path):
    # Black-box leak check: changing only state-after-submission columns
    # (start_time, end_time, duration, queue) must not change feat at all.
    a = _load(tmp_path, ROWS_A, "a.csv")
    b = _load(tmp_path, ROWS_B, "b.csv")
    for user in EXPECTED_FEAT:
        assert a[user].feat == b[user].feat, user


# ----------------------------------------------------------------------------------------
# R26  pluggable predictor in simulate
# ----------------------------------------------------------------------------------------
class FakePredictor:
    """Returns preds[job.id] (or `default`) and records every call in order."""

    def __init__(self, preds=None, default=1.0):
        self.preds = preds or {}
        self.default = default
        self.calls = []

    def predict(self, job):
        self.calls.append(("predict", job.id))
        return self.preds.get(job.id, self.default)

    def add(self, job, runtime):
        self.calls.append(("add", job.id, runtime))

    def clone(self):  # not required by R26; provided in case the simulator clones
        c = FakePredictor(self.preds, self.default)
        c.calls = self.calls
        return c


def test_r26_predict_at_queue_entry_add_at_finish():
    # 1 GPU. J1 arrives 0, runs 10 s (0..10). J2 arrives 5, waits, runs 10..13.
    # Expected event order: predict J1 (t=0), predict J2 (t=5), add J1 (t=10), add J2 (t=13).
    jobs = [Job(1, 0.0, 1, 10.0, user="x"), Job(2, 5.0, 1, 3.0, user="y")]
    fp = FakePredictor({1: 7.0, 2: 9.0})
    res = simulate(jobs, servers=1, gpus_per_server=1, policy="pbf", predictor=fp)
    r1, r2 = res.jobs[1], res.jobs[2]
    assert [c[:2] for c in fp.calls] == [("predict", 1), ("predict", 2), ("add", 1), ("add", 2)]
    # add receives end - start of the finished job (A5: compared to the record, so start-up included)
    assert fp.calls[2][2] == pytest.approx(r1.end - r1.start)
    assert fp.calls[3][2] == pytest.approx(r2.end - r2.start)
    # pred recorded on the job = predictor output
    assert r1.pred == pytest.approx(7.0)
    assert r2.pred == pytest.approx(9.0)


def test_r26_finish_is_added_before_simultaneous_arrival_is_predicted():
    # R23.1/R8: J1 runs 0..10; J2 arrives exactly at 10 -> add(J1) must precede predict(J2).
    jobs = [Job(1, 0.0, 1, 10.0, user="x"), Job(2, 10.0, 1, 3.0, user="x")]
    fp = FakePredictor()
    simulate(jobs, servers=1, gpus_per_server=1, policy="pbf", predictor=fp)
    assert [c[:2] for c in fp.calls] == [("predict", 1), ("add", 1), ("predict", 2), ("add", 2)]


def test_r26_each_job_predicted_once_and_added_once():
    jobs = [Job(i, float(i), 1, 4.0, user=f"u{i % 2}") for i in range(6)]
    fp = FakePredictor()
    simulate(jobs, servers=1, gpus_per_server=2, policy="pbf", predictor=fp)
    preds = [c[1] for c in fp.calls if c[0] == "predict"]
    adds = [c[1] for c in fp.calls if c[0] == "add"]
    assert sorted(preds) == list(range(6))
    assert sorted(adds) == list(range(6))


@pytest.mark.parametrize("p1,p2,first", [(1.0, 1000.0, 1), (1000.0, 1.0, 2)])
def test_r26_predictor_output_drives_order(p1, p2, first):
    # 1 GPU. J0 (pred 5) runs 0..100. J1 (50 s) arrives 1, J2 (5 s) arrives 2, both n=1.
    # At t=100 queue order key = n * pred (R19):
    #   p1=1, p2=1000 -> J1 first: J1 100..150, J2 150..155
    #   p1=1000, p2=1 -> J2 first: J2 100..105, J1 105..155
    # (Backfill cannot happen: there is only one GPU and it is busy until 100.)
    jobs = [Job(0, 0.0, 1, 100.0, user="z"), Job(1, 1.0, 1, 50.0, user="z"),
            Job(2, 2.0, 1, 5.0, user="z")]
    fp = FakePredictor({0: 5.0, 1: p1, 2: p2})
    res = simulate(jobs, servers=1, gpus_per_server=1, policy="pbf", predictor=fp)
    if first == 1:
        assert res.jobs[1].start == pytest.approx(100.0)
        assert res.jobs[2].start == pytest.approx(150.0)
    else:
        assert res.jobs[2].start == pytest.approx(100.0)
        assert res.jobs[1].start == pytest.approx(105.0)


def test_r26_history_and_pred_default_ignored_with_predictor():
    jobs = [Job(0, 0.0, 1, 100.0, user="z"), Job(1, 1.0, 1, 50.0, user="z"),
            Job(2, 2.0, 1, 5.0, user="z")]
    preds = {0: 5.0, 1: 1.0, 2: 1000.0}
    a = simulate(jobs, 1, 1, policy="pbf", predictor=FakePredictor(preds))
    # history that would make R18 prefer J2 (short), and a huge pred_default
    b = simulate(jobs, 1, 1, policy="pbf", predictor=FakePredictor(preds),
                 history=[("z", 1, 1.0)] * 5, pred_default=1e9)
    for i in range(3):
        assert a.jobs[i].start == pytest.approx(b.jobs[i].start)
        assert b.jobs[i].pred == pytest.approx(preds[i])


@pytest.mark.parametrize("pred2,j2_start", [(50.0, 2.0), (99.0, 110.0)])
def test_r26_backfill_uses_predictor_pred(pred2, j2_start):
    # 1 server x 2 GPUs.  J0 n=1, 100 s, pred 100, starts 0.
    # J1 n=2, 10 s, pred 10, arrives 1: blocked head. shadow = J0 start + pred = 0 + 100 = 100.
    # J2 n=1, 50 s, arrives 2. Keys: J1 = 2*10 = 20 < J2 = 1*pred2 -> J1 stays head.
    #   pred2=50: 2 + 50 = 52 <= 100 -> J2 backfills at 2 (ends 52); J1 starts 100 when J0 ends.
    #   pred2=99: 2 + 99 = 101 > 100 -> no backfill; J1 runs 100..110; J2 starts 110.
    jobs = [Job(0, 0.0, 1, 100.0, user="z"), Job(1, 1.0, 2, 10.0, user="z"),
            Job(2, 2.0, 1, 50.0, user="z")]
    fp = FakePredictor({0: 100.0, 1: 10.0, 2: pred2})
    res = simulate(jobs, servers=1, gpus_per_server=2, policy="pbf", predictor=fp)
    assert res.jobs[2].start == pytest.approx(j2_start)
    assert res.jobs[1].start == pytest.approx(100.0)
    # R24: reserved = first finite shadow while J1 was blocked head = 100; head_delay = 100 - 100 = 0
    assert res.jobs[1].reserved == pytest.approx(100.0)
    assert res.jobs[1].head_delay == pytest.approx(0.0)


def test_r26_r24_reserved_from_predicted_end_under_prediction():
    # 1 server x 2 GPUs. J0 n=1, real 100 s but pred 50 -> predicted end 0 + 50 = 50.
    # J1 n=2, pred 10, arrives 1 -> blocked head, first shadow = 50 -> reserved = 50.
    # J2 n=1, real 80 s, pred 40, arrives 2: key 40 > J1 key 20; 2 + 40 = 42 <= 50 -> backfills at 2,
    #   really ends 82. J0 really ends 100 -> J1 starts 100 (needs both GPUs; J2 freed one at 82).
    # head_delay(J1) = max(0, 100 - 50) = 50.
    jobs = [Job(0, 0.0, 1, 100.0, user="z"), Job(1, 1.0, 2, 10.0, user="z"),
            Job(2, 2.0, 1, 80.0, user="z")]
    fp = FakePredictor({0: 50.0, 1: 10.0, 2: 40.0})
    res = simulate(jobs, servers=1, gpus_per_server=2, policy="pbf", predictor=fp)
    assert res.jobs[2].start == pytest.approx(2.0)
    assert res.jobs[1].start == pytest.approx(100.0)
    assert res.jobs[1].reserved == pytest.approx(50.0)
    assert res.jobs[1].head_delay == pytest.approx(50.0)


@pytest.mark.parametrize("policy", ["fifo", "sjf", "backfill"])
def test_r26_other_policies_ignore_predictor(policy):
    jobs = [Job(0, 0.0, 1, 100.0, est=100.0, user="z"), Job(1, 1.0, 2, 10.0, est=10.0, user="z"),
            Job(2, 2.0, 1, 50.0, est=50.0, user="z"), Job(3, 3.0, 1, 5.0, est=5.0, user="y")]
    base = simulate(jobs, servers=1, gpus_per_server=2, policy=policy)
    fp = FakePredictor({0: 1e6, 1: 1e-3, 2: 1e6, 3: 1e6})
    withp = simulate(jobs, servers=1, gpus_per_server=2, policy=policy, predictor=fp)
    for i in range(4):
        assert withp.jobs[i].start == pytest.approx(base.jobs[i].start)
        assert withp.jobs[i].end == pytest.approx(base.jobs[i].end)
        assert withp.jobs[i].pred is None          # R24: pred only for pbf
    assert fp.calls == []                          # A6: "ignore" = never called


# ----------------------------------------------------------------------------------------
# R27.1  rolling estimate P_R (tested through lam=1, where predict = P_R exactly)
# ----------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pr_median():
    return QSSFPredictor(hand_rows(), q=0.5, lam=1.0, seed=0)


def test_r27_pr_user_n_last5_median_in_end_ts_order(pr_median):
    # a/1 in end_ts order: 10,20,30,40,50,60,70 -> last 5 = 30,40,50,60,70 -> median 50.
    # (Using list order 70,10,50,20,60,30,40 would give last 5 = 50,20,60,30,40 -> 40.)
    assert pr_median.predict(job("p", "a", 1)) == pytest.approx(50.0)


def test_r27_pr_fallback_to_n(pr_median):
    # unseen user, n=1 -> all n=1 runtimes 10..70 (7 values) -> median 40
    assert pr_median.predict(job("p", "nobody", 1)) == pytest.approx(40.0)
    # user "a" has no n=2 jobs -> n=2 level [100,300,500] -> median 300
    assert pr_median.predict(job("p", "a", 2)) == pytest.approx(300.0)
    # user None (no user known) -> n level as well (A12)
    assert pr_median.predict(job("p", None, 2)) == pytest.approx(300.0)


def test_r27_pr_fallback_to_all(pr_median):
    # n=4 never seen -> all 11 runtimes: 10,20,30,40,50,60,70,100,300,500,1000 -> 6th = 60
    assert pr_median.predict(job("p", "a", 4)) == pytest.approx(60.0)
    assert pr_median.predict(job("p", "nobody", 4)) == pytest.approx(60.0)


def test_r27_pr_single_value_level():
    p = QSSFPredictor(hand_rows(), q=0.5, lam=1.0, seed=0)
    # c/8 has one runtime 1000 -> median 1000
    assert p.predict(job("p", "c", 8)) == pytest.approx(1000.0)


def test_r27_add_updates_rolling_history():
    p = QSSFPredictor(hand_rows(), q=0.5, lam=1.0, seed=0)
    p.add(job("n1", "a", 1), 1000.0)
    # a/1 last 5 = 40,50,60,70,1000 -> median 60
    assert p.predict(job("p", "a", 1)) == pytest.approx(60.0)
    p.add(job("n2", "a", 1), 2000.0)
    # a/1 last 5 = 50,60,70,1000,2000 -> median 70
    assert p.predict(job("p", "a", 1)) == pytest.approx(70.0)
    # n=1 level now 10..70,1000,2000 (9 values) -> 5th = 50
    assert p.predict(job("p", "nobody", 1)) == pytest.approx(50.0)
    p.add(job("n3", "a", 1), 3000.0)
    # a/1 last 5 = 60,70,1000,2000,3000 -> median 1000
    assert p.predict(job("p", "a", 1)) == pytest.approx(1000.0)


def test_r27_add_new_user_and_new_n():
    p = QSSFPredictor(hand_rows(), q=0.5, lam=1.0, seed=0)
    p.add(job("n1", "newuser", 4), 7.0)
    # newuser/4 = [7] -> 7 ; n=4 level now [7] -> 7 for another user
    assert p.predict(job("p", "newuser", 4)) == pytest.approx(7.0)
    assert p.predict(job("p", "other", 4)) == pytest.approx(7.0)


@pytest.mark.parametrize("q,exp_a1,exp_n2,exp_all", [
    # nearest rank: sorted(x)[ceil(q*len) - 1]
    # a/1 last5 [30,40,50,60,70]; n=2 [100,300,500]; all 11 values [10..70,100,300,500,1000]
    (0.75, 60.0, 500.0, 300.0),   # ceil(3.75)=4 -> 60 ; ceil(2.25)=3 -> 500 ; ceil(8.25)=9 -> 300
    (0.9, 70.0, 500.0, 500.0),    # ceil(4.5)=5 -> 70  ; ceil(2.7)=3 -> 500  ; ceil(9.9)=10 -> 500
    (0.1, 30.0, 100.0, 20.0),     # ceil(0.5)=1 -> 30  ; ceil(0.3)=1 -> 100  ; ceil(1.1)=2 -> 20
])
def test_r27_pr_nearest_rank_quantile(q, exp_a1, exp_n2, exp_all):
    p = QSSFPredictor(hand_rows(), q=q, lam=1.0, seed=0)
    assert p.predict(job("p", "a", 1)) == pytest.approx(exp_a1)
    assert p.predict(job("p", "a", 2)) == pytest.approx(exp_n2)
    assert p.predict(job("p", "a", 4)) == pytest.approx(exp_all)


def test_r27_train_rows_not_modified():
    rows = hand_rows()
    snapshot = [dict(r) for r in rows]
    p = QSSFPredictor(rows, q=0.5, lam=1.0, seed=0)
    p.add(job("n1", "a", 1), 5.0)
    assert rows == snapshot


# ----------------------------------------------------------------------------------------
# R27.2 / R27.3  GBDT estimate P_M and the lam mix
# ----------------------------------------------------------------------------------------
def test_r27_predict_positive_finite(synth):
    for lam in (0.0, 0.5, 1.0):
        p = QSSFPredictor(synth, q=0.5, lam=lam, seed=0)
        for j in probe_jobs("A") + probe_jobs("B"):
            v = p.predict(j)
            assert math.isfinite(v) and v > 0


def test_r27_deterministic_same_seed(synth):
    a = QSSFPredictor(synth, q=0.5, lam=0.0, seed=0)
    b = QSSFPredictor(synth, q=0.5, lam=0.0, seed=0)
    for j in probe_jobs("A") + probe_jobs("B"):
        assert a.predict(j) == pytest.approx(b.predict(j), rel=1e-12)
        assert a.predict(j) == pytest.approx(a.predict(j), rel=1e-12)   # predict has no side effect


@pytest.mark.parametrize("lam", [0.5, 0.3])
def test_r27_lam_is_linear_mix_of_pure_pr_and_pure_pm(synth, lam):
    # predict = lam*P_R + (1-lam)*P_M; lam=1 gives P_R, lam=0 gives P_M (same model: lam does
    # not enter training, A18). So p_lam = lam*p_1 + (1-lam)*p_0 for every job.
    p1 = QSSFPredictor(synth, q=0.5, lam=1.0, seed=0)
    p0 = QSSFPredictor(synth, q=0.5, lam=0.0, seed=0)
    pl = QSSFPredictor(synth, q=0.5, lam=lam, seed=0)
    for j in probe_jobs("A") + probe_jobs("B"):
        assert pl.predict(j) == pytest.approx(lam * p1.predict(j) + (1 - lam) * p0.predict(j),
                                              rel=1e-9)


def test_r27_default_lam_and_q_are_half(synth):
    d = QSSFPredictor(synth)
    e = QSSFPredictor(synth, q=0.5, lam=0.5, seed=0)
    for j in probe_jobs("A"):
        assert d.predict(j) == pytest.approx(e.predict(j), rel=1e-12)


def test_r27_lam1_is_pure_pr_on_synthetic(synth):
    # lam=1 -> predict = P_R, which depends only on (user, num_gpus) and the rolling history,
    # never on feat. Two jobs with the same user/n but very different feat must get equal values.
    p = QSSFPredictor(synth, q=0.5, lam=1.0, seed=0)
    ja = job("p", "u0", 1, {"vc": "A", "cpu_num": 4, "node_num": 1, "hour": 1, "weekday": 1})
    jb = job("p", "u0", 1, {"vc": "B", "cpu_num": 64, "node_num": 8, "hour": 20, "weekday": 5})
    assert p.predict(ja) == pytest.approx(p.predict(jb), rel=1e-12)


def test_r27_gbdt_learns_strong_vc_effect(synth):
    # synth: vc A ~ 100 s, vc B ~ 10,000 s (lognormal noise sigma 0.3, median exactly the level).
    p = QSSFPredictor(synth, q=0.5, lam=0.0, seed=0)
    for j in probe_jobs("A"):
        assert 50.0 <= p.predict(j) <= 200.0
    for j in probe_jobs("B"):
        assert 5000.0 <= p.predict(j) <= 20000.0


def test_r27_q75_not_below_q50_on_average():
    rows = synth_rows(n_rows=300, sigma=0.8, seed=3)
    p50 = QSSFPredictor(rows, q=0.5, lam=0.0, seed=0)
    p75 = QSSFPredictor(rows, q=0.75, lam=0.0, seed=0)
    probes = probe_jobs("A", 20) + probe_jobs("B", 20)
    m50 = float(np.mean([p50.predict(j) for j in probes]))
    m75 = float(np.mean([p75.predict(j) for j in probes]))
    assert m75 >= m50


def test_r27_unseen_user_vc_and_missing_feat_do_not_crash(synth):
    for lam in (0.0, 0.5):
        p = QSSFPredictor(synth, q=0.5, lam=lam, seed=0)
        cases = [
            job("p1", "never_seen", 1, {"vc": "nowhere", "cpu_num": 4, "node_num": 1,
                                        "hour": 3, "weekday": 2}),
            job("p2", None, 1, {"vc": "A", "cpu_num": 4, "node_num": 1, "hour": 3, "weekday": 2}),
            Job("p3", 0.0, 1, 1.0, user="u1", feat=None),               # no feat at all
            job("p4", "u1", 1, {"vc": "A"}),                            # partial feat
            job("p5", "u1", 3, {}),                                      # unseen n, empty feat
        ]
        for j in cases:
            v = p.predict(j)
            assert math.isfinite(v) and v > 0


# ----------------------------------------------------------------------------------------
# R27.2  training rolling feature ln(P_R) uses only rows with end_ts <= submit_ts
# ----------------------------------------------------------------------------------------
def _block_rows(spacing):
    """200 rows, one user "u", n=1, all other features constant. Durations in blocks of 20:
    block 0 -> 10 s, block 1 -> 1000 s, alternating. Row i submitted at i*spacing.

    spacing = 1e5: every row ends (<= 1000 s) before the next submission. The correct (causal)
    ln(P_R) for row i = median of the previous 5 runtimes = the current block level for 17 of the
    20 rows of each block (positions 0-2 still see the previous level). So the feature predicts the
    target well: feature 10 -> 17x target 10 + 3x target 1000 per block (median 10), feature
    1000 -> median 1000. The GBDT learns P_M ~ P_R.

    spacing = 1e-3: all 200 rows are submitted within 0.2 s and every row ends at >= 10 s, so no
    row has a finished predecessor: the causal feature is the default for every row (constant),
    and with every other feature constant the model can only output one constant.
    """
    return [row("u", 1, 10.0 if (i // 20) % 2 == 0 else 1000.0, submit_ts=i * spacing)
            for i in range(200)]


def _pm_after_five(pred, runtime):
    c = pred.clone()
    for k in range(5):
        c.add(job(f"h{k}", "u", 1), runtime)
    # u/1 last 5 = 5 x runtime -> P_R = runtime
    return c.predict(job("probe", "u", 1))


def test_r27_training_feature_is_causal_sequential_case():
    # A14: the model input ln(P_R) at predict time uses the current rolling history.
    p = QSSFPredictor(_block_rows(1e5), q=0.5, lam=0.0, seed=0)
    low = _pm_after_five(p, 10.0)
    high = _pm_after_five(p, 1000.0)
    assert 5.0 <= low <= 20.0
    assert 500.0 <= high <= 2000.0
    # A leaky feature built from all rows (future included) would be the same for every row,
    # the model could not use it, and low == high.
    assert high / low > 10.0


def test_r27_training_feature_ignores_rows_not_yet_ended():
    # Same durations and order, but no row has ended at any row's submission -> feature constant
    # -> the GBDT cannot depend on ln(P_R) -> identical P_M for both rolling states.
    # An implementation that used submit order (instead of end_ts <= submit_ts) would learn the
    # same strong relation as in the sequential case and fail this test.
    p = QSSFPredictor(_block_rows(1e-3), q=0.5, lam=0.0, seed=0)
    low = _pm_after_five(p, 10.0)
    high = _pm_after_five(p, 1000.0)
    assert low == pytest.approx(high, rel=1e-9)


# ----------------------------------------------------------------------------------------
# R27.4  clone
# ----------------------------------------------------------------------------------------
def test_r27_clone_has_independent_rolling_history():
    p = QSSFPredictor(hand_rows(), q=0.5, lam=1.0, seed=0)
    c = p.clone()
    assert c.predict(job("p", "a", 1)) == pytest.approx(50.0)
    c.add(job("n1", "a", 1), 1000.0)
    c.add(job("n2", "a", 1), 2000.0)
    c.add(job("n3", "a", 1), 3000.0)
    # clone: a/1 last 5 = 60,70,1000,2000,3000 -> 1000 ; original unchanged -> 50
    assert c.predict(job("p", "a", 1)) == pytest.approx(1000.0)
    assert p.predict(job("p", "a", 1)) == pytest.approx(50.0)
    # and the other direction: original's adds are not seen by the clone
    p.add(job("m1", "b", 2), 900.0)
    # original b/2 = 100,300,500,900 (even count; not checked) ; clone b/2 still [100,300,500] -> 300
    assert c.predict(job("p", "b", 2)) == pytest.approx(300.0)


def test_r27_two_clones_do_not_see_each_other():
    p = QSSFPredictor(hand_rows(), q=0.5, lam=1.0, seed=0)
    c1, c2 = p.clone(), p.clone()
    c1.add(job("n1", "newuser", 4), 7.0)
    assert c1.predict(job("p", "newuser", 4)) == pytest.approx(7.0)
    # c2: newuser/4 and n=4 unknown -> all level -> 60
    assert c2.predict(job("p", "newuser", 4)) == pytest.approx(60.0)


def test_r27_clone_shares_trained_model(synth):
    p = QSSFPredictor(synth, q=0.5, lam=0.0, seed=0)
    c = p.clone()
    for j in probe_jobs("A") + probe_jobs("B"):
        assert c.predict(j) == pytest.approx(p.predict(j), rel=1e-12)


# ----------------------------------------------------------------------------------------
# R26 + R27 together: the real predictor plugged into simulate
# ----------------------------------------------------------------------------------------
def test_r26_r27_qssf_predictor_in_simulate_lam1():
    # lam=1 -> pred = P_R. 1 GPU.
    # J1 user a n=1 arrives 0 -> pred = 50 (a/1 last5 30..70). Runs 0..10 (10 s, start-up 0, A5).
    # J2 user a n=1 arrives 20 -> after add(J1, 10): a/1 last5 = 40,50,60,70,10 -> median 50.
    # J3 user a n=1 arrives 30 -> J2 (100 s, 20..120) running, add not yet -> still 50.
    p = QSSFPredictor(hand_rows(), q=0.5, lam=1.0, seed=0)
    jobs = [Job(1, 0.0, 1, 10.0, user="a", feat=dict(FEAT0)),
            Job(2, 20.0, 1, 100.0, user="a", feat=dict(FEAT0)),
            Job(3, 30.0, 1, 1.0, user="a", feat=dict(FEAT0))]
    res = simulate(jobs, servers=1, gpus_per_server=1, policy="pbf", predictor=p)
    assert res.jobs[1].pred == pytest.approx(50.0)
    assert res.jobs[2].pred == pytest.approx(50.0)
    assert res.jobs[3].pred == pytest.approx(50.0)
    # After the run all three finished jobs are in the predictor's rolling history:
    # a/1 last5 = 60,70,10,100,1 -> sorted 1,10,60,70,100 -> median 60
    assert p.predict(job("p", "a", 1)) == pytest.approx(60.0)
