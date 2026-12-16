"""Tests for REQUIREMENTS.md v3 (R11 clarified, R22-R24), written before the code.
Every expected value is worked out by hand in the comment next to it. startup_s = 0 unless stated."""
import random
import pytest
from gpusim import Job, simulate
from gpusim.traces import load_helios


def J(i, arr, n, dur, user=None, est=None):
    return Job(i, arr, n, dur, est=est, user=user)


# ---------- R23.1 prediction ----------
def test_R23_pred_uses_last5_of_user_same_ngpu():
    # u's 1-GPU history 1,2,3,4,5,100 -> last 5 = 2,3,4,5,100 -> median 4
    h = [("u", 1, x) for x in (1, 2, 3, 4, 5, 100)]
    r = simulate([J("A", 0, 1, 2, "u")], policy="pbf", history=h)
    assert r.jobs["A"].pred == 4


def test_R23_pred_fallbacks_and_default():
    # B: no (v,1) and no ngpu=1 jobs -> median of all = median(6, 8) = 7.  Empty history -> pred_default 2.5
    r = simulate([J("B", 0, 1, 1, "v")], policy="pbf", history=[("u", 2, 6), ("w", 2, 8)])
    assert r.jobs["B"].pred == 7
    r = simulate([J("C", 0, 1, 1, "v")], policy="pbf", pred_default=2.5)
    assert r.jobs["C"].pred == 2.5


def test_R23_finished_job_feeds_prediction_and_history_not_modified():
    # A (u, 1 GPU, 4 s) has pred = default 1.0, runs 0-4 -> history gets (u,1,4).
    # B arrives at 4: R8 finish first -> B sees (u,1,4) -> pred 4.
    h = []
    r = simulate([J("A", 0, 1, 4, "u"), J("B", 4, 1, 2, "u")], policy="pbf", history=h)
    assert r.jobs["A"].pred == 1.0 and r.jobs["B"].pred == 4
    assert h == []


def test_R23_runtime_added_to_history_includes_startup():
    # startup 3: A runs 0-7 (3 + 4) -> history (u,1,7); B arrives at 10 -> pred 7
    r = simulate([J("A", 0, 1, 4, "u"), J("B", 10, 1, 2, "u")], policy="pbf", startup_s=3)
    assert r.jobs["B"].pred == 7


# ---------- R23.2 order, R24 reserved / head_delay ----------
def test_R23_R24_gpu_time_order_and_misprediction_delay():
    # 1x2. History: (u,2,3) (v,1,5).  A(w, 2 GPU, 10 s) at 0: pred = median ngpu=2 = 3 -> runs 0-10.
    # At 1: B(u, 2 GPU, pred 3, GPU time 6), C(v, 1 GPU, pred 5, GPU time 5) -> order C, B.
    # Head C blocked; shadow = A's predicted end 0 + 3 = 3 -> C.reserved = 3. A really ends 10.
    # At 10: C starts (1 GPU), B blocked, shadow = C start + pred = 15 -> B.reserved = 15.
    # C really runs 4 s: 10-14; B starts 14 (<= 15, head_delay 0). C.head_delay = 10 - 3 = 7.
    h = [("u", 2, 3), ("v", 1, 5)]
    r = simulate([J("A", 0, 2, 10, "w"), J("B", 1, 2, 2, "u"), J("C", 1, 1, 4, "v")],
                 gpus_per_server=2, policy="pbf", history=h)
    a, b, c = r.jobs["A"], r.jobs["B"], r.jobs["C"]
    assert (a.pred, b.pred, c.pred) == (3, 3, 5)
    assert c.start == 10 and c.end == 14 and b.start == 14 and b.end == 16
    assert c.reserved == 3 and c.head_delay == 7
    assert b.reserved == 15 and b.head_delay == 0
    assert a.reserved is None and a.head_delay is None
    assert r.metrics["head_delayed"] == 1


# ---------- R23.3 backfill on predictions ----------
def test_R23_backfill_on_wrong_prediction_delays_head():
    # 1x2. A(u1, 1 GPU, 10 s, pred 10) runs 0-10 on one GPU.
    # B(u2, 2 GPU, pred 3 -> GPU time 6) at 1: blocked, shadow = 0 + 10 = 10 -> reserved 10.
    # C(u3, 1 GPU, pred 7 -> GPU time 7, behind B) at 2: fits, 2 + 7 = 9 <= 10 -> backfilled at 2.
    # C really runs 20 s: 2-22. B gets both GPUs only at 22 -> head_delay 12.
    h = [("u1", 1, 10), ("u2", 2, 3), ("u3", 1, 7)]
    r = simulate([J("A", 0, 1, 10, "u1"), J("B", 1, 2, 5, "u2"), J("C", 2, 1, 20, "u3")],
                 gpus_per_server=2, policy="pbf", history=h)
    assert r.jobs["C"].start == 2 and r.jobs["B"].start == 22
    assert r.jobs["B"].reserved == 10 and r.jobs["B"].head_delay == 12
    assert r.metrics["head_delayed"] == 1


def test_R23_backfill_refused_when_prediction_passes_shadow():
    # As above but C pred 9: 2 + 9 = 11 > 10 -> waits. A ends 10, B 10-15 (head_delay 0).
    # At 10 C becomes the blocked head: shadow = B start + B pred = 10 + 3 = 13 -> reserved 13.
    # B really runs 5 s -> C starts 15 -> head_delay 2.
    h = [("u1", 1, 10), ("u2", 2, 3), ("u3", 1, 9)]
    r = simulate([J("A", 0, 1, 10, "u1"), J("B", 1, 2, 5, "u2"), J("C", 2, 1, 20, "u3")],
                 gpus_per_server=2, policy="pbf", history=h)
    assert r.jobs["B"].start == 10 and r.jobs["C"].start == 15
    assert r.jobs["B"].head_delay == 0
    assert r.jobs["C"].reserved == 13 and r.jobs["C"].head_delay == 2
    assert r.metrics["head_delayed"] == 1


def test_R23_est_is_ignored_by_pbf():
    # 1 GPU. A runs 0-5. B(est 100), C(est 1) same user and ngpu -> same pred 3 -> arrival order: B then C.
    h = [("x", 1, 3)]
    r = simulate([J("A", 0, 1, 5, "y"), J("B", 1, 1, 2, "x", est=100), J("C", 2, 1, 2, "x", est=1)],
                 policy="pbf", history=h)
    assert r.jobs["B"].start == 5 and r.jobs["C"].start == 7


# ---------- R11 clarified + R24 for backfill ----------
def test_R11_shadow_uses_estimate_of_running_job():
    # 1x2. A(1 GPU, 10 s, est 4) 0-10. B(2 GPU) at 1: shadow = 0 + 0 + 4 = 4 -> reserved 4.
    # C(1 GPU, 2 s, est 5) at 2: 2 + 5 = 7 > 4 -> not backfilled (true-remaining rule would give shadow 10).
    # A ends 10 -> B 10-15 (head_delay 10 - 4 = 6), C 15-17.
    r = simulate([J("A", 0, 1, 10, est=4), J("B", 1, 2, 5), J("C", 2, 1, 2, est=5)],
                 gpus_per_server=2, policy="backfill")
    assert r.jobs["B"].start == 10 and r.jobs["C"].start == 15
    assert r.jobs["B"].reserved == 4 and r.jobs["B"].head_delay == 6
    assert r.jobs["B"].pred is None and r.metrics["head_delayed"] == 1


def test_R11_shadow_includes_startup():
    # startup 1. A(1 GPU, 9 s) 0-10, predicted end 0 + 1 + 9 = 10. B(2 GPU) at 1 -> reserved 10.
    # C(1 GPU, 6 s) at 2: 2 + 1 + 6 = 9 <= 10 -> backfilled at 2, ends 9. B starts 10, head_delay 0.
    r = simulate([J("A", 0, 1, 9), J("B", 1, 2, 5), J("C", 2, 1, 6)],
                 gpus_per_server=2, policy="backfill", startup_s=1)
    assert r.jobs["C"].start == 2 and r.jobs["B"].start == 10 and r.jobs["B"].reserved == 10


def test_R24_fifo_and_sjf_have_no_reservations():
    r = simulate([J("A", 0, 1, 10), J("B", 1, 2, 5)], gpus_per_server=2, policy="fifo")
    assert r.jobs["B"].reserved is None and r.jobs["B"].pred is None and r.metrics["head_delayed"] == 0


# ---------- R22 user from Helios ----------
def test_R22_load_helios_reads_user(tmp_path):
    p = tmp_path / "cluster_log.csv"
    p.write_text("job_id,user,vc,gpu_num,cpu_num,node_num,state,submit_time,start_time,end_time,duration,queue\n"
                 "1,uA,vc,1,1,1,COMPLETED,2020-06-01 00:00:10,2020-06-01 00:00:20,2020-06-01 00:01:20,60,10\n")
    jobs, _ = load_helios(str(p))
    assert jobs[0].user == "uA"


# ---------- invariants for pbf on random traces ----------
@pytest.mark.parametrize("seed", range(5))
def test_pbf_invariants_random(seed):
    rng = random.Random(seed)
    users = ["a", "b", "c"]
    jobs = [J(f"j{i}", round(rng.uniform(0, 100), 2), rng.choice([1, 1, 2, 4, 8]), round(rng.uniform(1, 30), 2),
              rng.choice(users)) for i in range(60)]
    h = [(rng.choice(users), rng.choice([1, 2, 4, 8]), round(rng.uniform(1, 30), 2)) for _ in range(20)]
    r = simulate(jobs, servers=2, gpus_per_server=4, policy="pbf", history=h, startup_s=rng.choice([0, 1.5]))
    assert set(r.jobs) == {j.id for j in jobs}
    for j in jobs:
        rec = r.jobs[j.id]
        assert rec.start >= j.arrival - 1e-9 and len(rec.gpus) == j.num_gpus
        if rec.reserved is not None:
            assert rec.head_delay == pytest.approx(max(0.0, rec.start - rec.reserved))
    for t in sorted({rec.start for rec in r.jobs.values()}):
        busy = [g for rec in r.jobs.values() if rec.start <= t < rec.end - 1e-9 for g in rec.gpus]
        assert len(busy) == len(set(busy))
