"""Tests derived from REQUIREMENTS.md (written before the code).
Every expected value is worked out by hand in the comment next to it."""
import random
import pytest
from gpusim import Job, simulate

J = Job


def run(jobs, **kw):
    return simulate(jobs, **kw)


# ---------- R9 FIFO, R12 per-job outputs ----------
def test_R9_fifo_order_single_gpu():
    # 1 GPU. A arrives 0 (10 s), B at 1 (5 s), C at 2 (2 s).
    # FIFO: A 0-10, B 10-15, C 15-17.  JCT: 10, 14, 15.  wait: 0, 9, 13.
    r = run([J("A", 0, 1, 10), J("B", 1, 1, 5), J("C", 2, 1, 2)], policy="fifo")
    assert [(r.jobs[k].start, r.jobs[k].end) for k in "ABC"] == [(0, 10), (10, 15), (15, 17)]
    assert [r.jobs[k].jct for k in "ABC"] == [10, 14, 15]
    assert [r.jobs[k].wait for k in "ABC"] == [0, 9, 13]
    assert r.metrics["avg_jct"] == pytest.approx(13.0)      # (10+14+15)/3
    assert r.metrics["makespan"] == pytest.approx(17.0)


def test_R9_fifo_head_of_line_blocking():
    # 1 server x 2 GPUs. A(0, 1 GPU, 10). B(1, 2 GPUs, 5) blocked until 10.
    # C(2, 1 GPU, 3) fits now, but FIFO must NOT let it pass B: B 10-15, C 15-18.
    r = run([J("A", 0, 1, 10), J("B", 1, 2, 5), J("C", 2, 1, 3)], gpus_per_server=2, policy="fifo")
    assert (r.jobs["B"].start, r.jobs["C"].start) == (10, 15)


# ---------- R10 SJF ----------
def test_R10_sjf_picks_shortest_waiting_job():
    # Same jobs as FIFO test. At 0 only A exists -> A 0-10.
    # At 10 queue = B(5), C(2): C first 10-12, then B 12-17.  JCT A10, B16, C10.
    r = run([J("A", 0, 1, 10), J("B", 1, 1, 5), J("C", 2, 1, 2)], policy="sjf")
    assert (r.jobs["C"].start, r.jobs["B"].start) == (10, 12)
    assert [r.jobs[k].jct for k in "ABC"] == [10, 16, 10]


def test_R10_sjf_uses_estimate_not_true_duration():
    # B est 1 (true 5), C est 9 (true 2): SJF trusts est -> B before C.
    r = run([J("A", 0, 1, 10), J("B", 1, 1, 5, est=1), J("C", 2, 1, 2, est=9)], policy="sjf")
    assert r.jobs["B"].start == 10 and r.jobs["C"].start == 15


def test_R10_sjf_tie_broken_by_arrival():
    r = run([J("A", 0, 1, 10), J("B", 2, 1, 4), J("C", 1, 1, 4)], policy="sjf")
    assert r.jobs["C"].start == 10 and r.jobs["B"].start == 14   # C arrived earlier


# ---------- R3 gang ----------
def test_R3_gang_all_gpus_at_once():
    # 1 server x 2 GPUs. A(0,1 GPU,10) holds GPU0. B(1, 2 GPUs, 5): 1 GPU free from t=1,
    # but gang needs both -> B starts 10, ends 15, on 2 distinct GPUs.
    r = run([J("A", 0, 1, 10), J("B", 1, 2, 5)], gpus_per_server=2)
    assert (r.jobs["B"].start, r.jobs["B"].end) == (10, 15)
    assert len(set(r.jobs["B"].gpus)) == 2


# ---------- R4 locality ----------
def test_R4_multi_server_job_needs_whole_free_servers():
    # 2 servers x 2 GPUs. A(0,1,10) on s0. B(1, 4 GPUs, 5) needs 2 fully free servers -> waits to 10.
    r = run([J("A", 0, 1, 10), J("B", 1, 4, 5)], servers=2, gpus_per_server=2)
    assert r.jobs["B"].start == 10
    assert {g[0] for g in r.jobs["B"].gpus} == {0, 1}


def test_R4_job_cannot_span_servers_when_it_fits_in_one():
    # 2x2. A(0,1,10) s0; B(0,1,10) best-fit -> s0; C(0,1,3) s1; D(0,1,3) s1.
    # E(1, 2 GPUs, 5) needs one server with 2 free: none until C,D end at 3 -> E starts 3.
    r = run([J("A", 0, 1, 10), J("B", 0, 1, 10), J("C", 0, 1, 3), J("D", 0, 1, 3), J("E", 1, 2, 5)],
            servers=2, gpus_per_server=2)
    assert r.jobs["E"].start == 3
    assert len({g[0] for g in r.jobs["E"].gpus}) == 1


def test_R4_invalid_multi_server_size_rejected():
    r = run([J("A", 0, 3, 5)], servers=2, gpus_per_server=2)   # 3 > 2 and not a multiple of 2
    assert "A" in r.rejected and "A" not in r.jobs


# ---------- R5 placement ----------
def _placement_trace():
    # 2x2. X(0,2,3) -> s0 (tie, lowest index). Y(0,1,10) -> s1. t=3: X ends -> s0 free 2, s1 free 1.
    # Z(4,1,10): best_fit -> s1 (fewest free that fits); first_fit -> s0.
    # W(5,2,5): best_fit: s0 has 2 free -> starts 5.  first_fit: s0 has 1, s1 has 1 -> waits
    # until Y ends at 10 (s1 free 2) -> starts 10.
    return [J("X", 0, 2, 3), J("Y", 0, 1, 10), J("Z", 4, 1, 10), J("W", 5, 2, 5)]


def test_R5_best_fit_reduces_fragmentation():
    r = run(_placement_trace(), servers=2, gpus_per_server=2, placement="best_fit")
    assert r.jobs["Z"].gpus[0][0] == 1 and r.jobs["W"].start == 5


def test_R5_first_fit():
    r = run(_placement_trace(), servers=2, gpus_per_server=2, placement="first_fit")
    assert r.jobs["Z"].gpus[0][0] == 0 and r.jobs["W"].start == 10


# ---------- R6 startup, R7 sharing ----------
def test_R6_startup_adds_to_runtime():
    r = run([J("A", 0, 1, 10)], startup_s=2)          # 2 s start + 10 s compute -> end 12
    assert r.jobs["A"].end == pytest.approx(12)


def test_R7_two_jobs_share_one_gpu():
    # slots 2, slowdown[2] = 2. A(0,10), B(5,10).
    # 0-5 A alone: 5 done. From 5 both at rate 0.5: A needs 5 more -> 10 s -> A ends 15.
    # B has 5 done at 15, 5 left alone -> ends 20.
    r = run([J("A", 0, 1, 10), J("B", 5, 1, 10)], slots_per_gpu=2, slowdown={1: 1, 2: 2})
    assert r.jobs["A"].end == pytest.approx(15) and r.jobs["B"].end == pytest.approx(20)


def test_R6_R7_startup_is_not_slowed_and_does_not_share():
    # startup 2, slots 2, slowdown[2]=2. A(0,10), B(4,10).
    # A: start 0-2, computes alone 2-6 (B is only starting 4-6) -> 4 done.
    # From 6 both compute at 0.5: A needs 6 -> 12 s -> ends 18. B: 6 done at 18, 4 left alone -> ends 22.
    r = run([J("A", 0, 1, 10), J("B", 4, 1, 10)], slots_per_gpu=2, slowdown={1: 1, 2: 2}, startup_s=2)
    assert r.jobs["A"].end == pytest.approx(18) and r.jobs["B"].end == pytest.approx(22)


# ---------- R8 event order ----------
def test_R8_finish_before_arrival_at_same_time():
    r = run([J("A", 0, 1, 5), J("B", 5, 1, 3)])
    assert r.jobs["B"].start == 5 and r.jobs["B"].wait == 0


# ---------- R11 backfill ----------
def test_R11_backfill_short_job_without_delaying_head():
    # 1x2. A(0,1,10). B(1,2,5) blocked, shadow time = 10. C(2,1,5) ends 7 <= 10 -> backfilled at 2.
    # B still starts at 10 (not delayed).  FIFO would run C at 15.
    r = run([J("A", 0, 1, 10), J("B", 1, 2, 5), J("C", 2, 1, 5)], gpus_per_server=2, policy="backfill")
    assert r.jobs["C"].start == 2 and r.jobs["B"].start == 10


def test_R11_backfill_refuses_job_that_would_delay_head():
    # Same, but C runs 9: 2+9 = 11 > 10 -> not backfilled. B 10-15, C after B at 15.
    r = run([J("A", 0, 1, 10), J("B", 1, 2, 5), J("C", 2, 1, 9)], gpus_per_server=2, policy="backfill")
    assert r.jobs["B"].start == 10 and r.jobs["C"].start == 15


# ---------- R13 metrics ----------
def test_R13_utilization():
    r = run([J("A", 0, 1, 10)], gpus_per_server=2)    # busy 10 GPU-s / (2 GPUs x 10 s) = 0.5
    assert r.metrics["utilization"] == pytest.approx(0.5)


def test_R13_fragmentation_gpu_seconds():
    # 2x2: s0 = A(10 s), B(3 s); s1 = C(10 s), D(3 s). At 3: 1 free GPU on each server (2 free, split).
    # E(4, 2 GPUs, 5) cannot be placed although 2 GPUs are free -> fragmented 4..10: 2 GPUs x 6 s = 12.
    # (3..4: queue empty -> 0.)  E runs 10-15.
    r = run([J("A", 0, 1, 10), J("B", 0, 1, 3), J("C", 0, 1, 10), J("D", 0, 1, 3), J("E", 4, 2, 5)],
            servers=2, gpus_per_server=2)
    assert r.jobs["E"].start == 10
    assert r.metrics["frag_gpu_s"] == pytest.approx(12)


def test_R13_jain_fairness():
    # FIFO test: slowdowns 10/10=1, 14/5=2.8, 15/2=7.5. Jain = (11.3)^2 / (3 x 65.09) = 0.65392
    r = run([J("A", 0, 1, 10), J("B", 1, 1, 5), J("C", 2, 1, 2)], policy="fifo")
    assert r.metrics["jain"] == pytest.approx(0.65392, abs=1e-4)


# ---------- Invariants I1-I5 on random traces ----------
@pytest.mark.parametrize("policy", ["fifo", "sjf", "backfill"])
@pytest.mark.parametrize("seed", range(5))
def test_invariants_random(policy, seed):
    rng = random.Random(seed)
    S, G, slots, st = 2, 4, rng.choice([1, 2]), rng.choice([0, 1.5])
    jobs = [J(f"j{i}", round(rng.uniform(0, 100), 2), rng.choice([1, 1, 2, 4, 8]), round(rng.uniform(1, 30), 2))
            for i in range(60)]
    r = run(jobs, servers=S, gpus_per_server=G, slots_per_gpu=slots, slowdown={1: 1, 2: 2.4},
            startup_s=st, policy=policy)
    assert set(r.jobs) == {j.id for j in jobs}                                   # I3
    for j in jobs:
        rec = r.jobs[j.id]
        assert rec.start >= j.arrival - 1e-9                                     # I2
        assert len(rec.gpus) == j.num_gpus                                       # R3
        if slots == 1:
            assert rec.end - rec.start == pytest.approx(st + j.duration)         # I4
    for t in sorted({rec.start for rec in r.jobs.values()}):                     # I1
        load = {}
        for rec in r.jobs.values():
            if rec.start <= t < rec.end - 1e-9:
                for g in rec.gpus:
                    load[g] = load.get(g, 0) + 1
        assert max(load.values()) <= slots
    if policy == "fifo":                                                         # I5
        order = sorted(jobs, key=lambda j: j.arrival)
        starts = [r.jobs[j.id].start for j in order]
        assert all(a <= b + 1e-9 for a, b in zip(starts, starts[1:]))
