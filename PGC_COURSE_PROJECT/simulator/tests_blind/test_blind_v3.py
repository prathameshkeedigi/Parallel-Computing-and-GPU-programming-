"""Blind tests for REQUIREMENTS.md v3 (R11 clarified, R22, R23, R24).

Written only from simulator/REQUIREMENTS.md, lab_dual/REQUIREMENTS_POLICY.md (R18-R21)
and the interface contract. The simulator code was not read. Every expected value is
worked out by hand in the comments. Interpretations of unclear points: AMBIGUITIES.md.

Default cluster in most tests: 1 server x 2 GPUs, slots_per_gpu = 1, startup_s = 0.
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import copy

import pytest

from gpusim import Job, simulate


def run(jobs, **kw):
    kw.setdefault("servers", 1)
    kw.setdefault("gpus_per_server", 2)
    return simulate(jobs, **kw)


# ---------------------------------------------------------------------------
# R22 Job user
# ---------------------------------------------------------------------------

def test_r22_user_defaults_to_none():
    j = Job(1, 0.0, 1, 5.0)
    assert j.user is None          # R22: optional user, default None
    assert j.est == 5.0            # R2: est defaults to duration


def test_r22_user_is_stored():
    j = Job(1, 0.0, 1, 5.0, user="alice")
    assert j.user == "alice"


# ---------------------------------------------------------------------------
# R23.1 Prediction (R18 predictor at queue entry)
# ---------------------------------------------------------------------------

def test_r23_pred_default_with_empty_history():
    # Empty history -> R18 rule 4 -> pred = pred_default = 5.5.
    res = run([Job(1, 0.0, 1, 3.0, user="a")], policy="pbf", history=[], pred_default=5.5)
    assert res.jobs[1].pred == pytest.approx(5.5)


def test_r23_pred_default_is_1_when_not_given():
    # history=None and no pred_default -> history empty -> default 1.0.
    res = run([Job(1, 0.0, 1, 3.0, user="a")], policy="pbf")
    assert res.jobs[1].pred == pytest.approx(1.0)


def test_r23_predictor_rules_1_2_3():
    # History (oldest first): user a 1-GPU runtimes 10,20,30,40,50,60; user z 2-GPU 7.
    hist = [("a", 1, 10.0), ("a", 1, 20.0), ("a", 1, 30.0), ("a", 1, 40.0),
            ("a", 1, 50.0), ("a", 1, 60.0), ("z", 2, 7.0)]
    # Big cluster (8 x 2) so every job starts at t=0; all arrive at 0 and run 100 s,
    # so no job finishes before another arrives (history stays the pre-history).
    jobs = [
        Job(1, 0.0, 1, 100.0, user="a"),  # rule 1: last 5 of a/1-GPU = 20..60 -> median 40
        Job(2, 0.0, 1, 100.0, user="b"),  # rule 2: all 1-GPU = 10..60 -> median (30+40)/2 = 35
        Job(3, 0.0, 2, 100.0, user="a"),  # rule 2: a has no 2-GPU jobs; 2-GPU = [7] -> 7
        Job(4, 0.0, 4, 100.0, user="b"),  # rule 3: no 4-GPU jobs; all 7 values
                                          #   sorted 7,10,20,30,40,50,60 -> median 30
    ]
    res = simulate(jobs, servers=8, gpus_per_server=2, policy="pbf", history=hist)
    assert res.jobs[1].pred == pytest.approx(40.0)
    assert res.jobs[2].pred == pytest.approx(35.0)
    assert res.jobs[3].pred == pytest.approx(7.0)
    assert res.jobs[4].pred == pytest.approx(30.0)


def test_r23_finished_jobs_join_history_and_last5_window():
    # Pre-history: user a, 1 GPU, five runs of 100 s.
    hist = [("a", 1, 100.0)] * 5
    hist_copy = copy.deepcopy(hist)
    # Each job runs 1 s on a free GPU and finishes exactly when the next arrives;
    # R8: finish before arrival, so the finished job is in history at that arrival.
    jobs = [Job(i, float(i), 1, 1.0, user="a") for i in range(4)]
    res = run(jobs, policy="pbf", history=hist)
    # J0 at t=0: last5 = 100,100,100,100,100 -> 100
    assert res.jobs[0].pred == pytest.approx(100.0)
    # J1 at t=1: J0 added (a,1,1) -> last5 = 100,100,100,100,1 -> median 100
    assert res.jobs[1].pred == pytest.approx(100.0)
    # J2 at t=2: last5 = 100,100,100,1,1 -> median 100
    assert res.jobs[2].pred == pytest.approx(100.0)
    # J3 at t=3: last5 = 100,100,1,1,1 -> median 1
    assert res.jobs[3].pred == pytest.approx(1.0)
    # R23: the caller's history list is not modified.
    assert hist == hist_copy


def test_r23_history_not_mutated_simple():
    hist = [("a", 1, 3.0)]
    run([Job(1, 0.0, 1, 2.0, user="a"), Job(2, 5.0, 1, 2.0, user="a")],
        policy="pbf", history=hist)
    # J1 finishes at 2, but the caller's list must still hold only the pre-history.
    assert hist == [("a", 1, 3.0)]


def test_r23_finished_runtime_includes_startup_and_only_finished_jobs_count():
    # startup_s = 1, empty history, pred_default 1.
    # J0: arr 0, start 0, end 0+1+5 = 6 -> adds (u,1,6) at t=6.
    # J2: arr 3 (J0 still running) -> history empty -> pred 1.0 (default);
    #     runs on the other GPU 3..3+1+10 = 14.
    # J1: arr 6 = J0 end; R8 finish first -> history [(u,1,6)] -> pred 6 (incl. start-up).
    jobs = [Job(0, 0.0, 1, 5.0, user="u"),
            Job(2, 3.0, 1, 10.0, user="u"),
            Job(1, 6.0, 1, 2.0, user="u")]
    res = run(jobs, policy="pbf", startup_s=1.0, history=[], pred_default=1.0)
    assert res.jobs[0].pred == pytest.approx(1.0)
    assert res.jobs[2].pred == pytest.approx(1.0)
    assert res.jobs[1].pred == pytest.approx(6.0)


# ---------------------------------------------------------------------------
# R23.2 Order by predicted GPU time, R23.3 backfill, R23.4 est ignored, R24
# ---------------------------------------------------------------------------

ORDER_HIST = [("p", 2, 3.0), ("q", 1, 5.0), ("r", 1, 2.0)]


def order_jobs(est_a=None, est_b=None, est_c=None):
    # J0 (x, 2 GPU): x has no history; 2-GPU entries [3] -> pred 3; runs 0..10, predicted end 3.
    # At t=1: A (p,2 GPU) pred 3 -> GPU time 6; B (q,1) pred 5 -> 5; C (r,1) pred 2 -> 2.
    return [Job(0, 0.0, 2, 10.0, user="x"),
            Job(1, 1.0, 2, 5.0, est=est_a, user="p"),   # A
            Job(2, 1.0, 1, 5.0, est=est_b, user="q"),   # B
            Job(3, 1.0, 1, 2.0, est=est_c, user="r")]   # C


def test_r23_gpu_time_order_starts():
    # Queue order C(2) < B(5) < A(6). Head C blocked at t=1.
    # t=10 J0 ends: C starts (1 GPU), B is head and fits -> starts too. A blocked.
    # C ends 12, B ends 15 -> A starts 15, ends 20.
    res = run(order_jobs(), policy="pbf", history=ORDER_HIST)
    assert res.jobs[0].pred == pytest.approx(3.0)
    assert res.jobs[1].pred == pytest.approx(3.0)
    assert res.jobs[2].pred == pytest.approx(5.0)
    assert res.jobs[3].pred == pytest.approx(2.0)
    assert res.jobs[3].start == pytest.approx(10.0)   # C
    assert res.jobs[2].start == pytest.approx(10.0)   # B
    assert res.jobs[1].start == pytest.approx(15.0)   # A
    assert res.jobs[1].end == pytest.approx(20.0)


def test_r23_gpu_time_order_metrics():
    res = run(order_jobs(), policy="pbf", history=ORDER_HIST)
    # JCTs: J0 10, A 20-1 = 19, B 15-1 = 14, C 12-1 = 11 -> avg 54/4 = 13.5
    assert res.metrics["avg_jct"] == pytest.approx(13.5)
    # makespan = 20 - 0
    assert res.metrics["makespan"] == pytest.approx(20.0)


def test_r24_pbf_reserved_and_head_delay_in_order_trace():
    res = run(order_jobs(), policy="pbf", history=ORDER_HIST)
    # C: blocked head at t=1; shadow = J0 predicted end 0+3 = 3 -> reserved 3;
    #    started 10 -> head_delay 10-3 = 7.
    assert res.jobs[3].reserved == pytest.approx(3.0)
    assert res.jobs[3].head_delay == pytest.approx(7.0)
    # A: blocked head at t=10 after C and B start; running C pred end 10+2 = 12,
    #    B 10+5 = 15; A needs 2 GPUs -> shadow 15. Starts 15 -> head_delay 0.
    assert res.jobs[1].reserved == pytest.approx(15.0)
    assert res.jobs[1].head_delay == pytest.approx(0.0)
    # B and J0 were never the blocked head -> None.
    assert res.jobs[2].reserved is None and res.jobs[2].head_delay is None
    assert res.jobs[0].reserved is None and res.jobs[0].head_delay is None
    # Only C has head_delay > 0.
    assert res.metrics["head_delayed"] == 1


def test_r23_est_ignored_by_pbf():
    # Same trace with est values that would invert any est-based order. R23.4: est unused.
    base = run(order_jobs(), policy="pbf", history=ORDER_HIST)
    odd = run(order_jobs(est_a=0.1, est_b=1000.0, est_c=500.0), policy="pbf", history=ORDER_HIST)
    for i in range(4):
        assert odd.jobs[i].start == pytest.approx(base.jobs[i].start)
        assert odd.jobs[i].end == pytest.approx(base.jobs[i].end)
        assert odd.jobs[i].pred == pytest.approx(base.jobs[i].pred)


TIE_HIST = [("u", 1, 4.0), ("v", 2, 2.0)]


def test_r23_tie_broken_by_arrival_not_pred():
    # J0 (v,2 GPU) pred 2, runs 0..10, predicted end 2.
    # X (u,1 GPU, arr 1) pred 4 -> GPU time 4; Y (v,2 GPU, arr 2) pred 2 -> GPU time 4. Tie -> arrival: X first.
    jobs = [Job(0, 0.0, 2, 10.0, user="v"),
            Job(1, 1.0, 1, 3.0, user="u"),   # X
            Job(2, 2.0, 2, 3.0, user="v")]   # Y
    res = run(jobs, policy="pbf", history=TIE_HIST)
    # t=10: X starts (ends 13); Y blocked. t=13: Y starts, ends 16.
    assert res.jobs[1].start == pytest.approx(10.0)
    assert res.jobs[2].start == pytest.approx(13.0)
    # X reserved: first shadow at t=1 = J0 predicted end 2 -> head_delay 10-2 = 8.
    assert res.jobs[1].reserved == pytest.approx(2.0)
    assert res.jobs[1].head_delay == pytest.approx(8.0)
    # Y reserved: at t=10 running X predicted end 10+4 = 14 -> 14; start 13 -> head_delay 0.
    assert res.jobs[2].reserved == pytest.approx(14.0)
    assert res.jobs[2].head_delay == pytest.approx(0.0)
    assert res.metrics["head_delayed"] == 1


def test_r23_tie_same_arrival_broken_by_input_order():
    # J0 (v,2) pred 2 runs 0..10. P and Q both (v,2 GPU), arr 1, pred 2 -> GPU time 4 each.
    # P is listed first (id 5), Q second (id 3, smaller id, shorter duration).
    jobs = [Job(0, 0.0, 2, 10.0, user="v"),
            Job(5, 1.0, 2, 5.0, user="v"),   # P
            Job(3, 1.0, 2, 1.0, user="v")]   # Q
    res = run(jobs, policy="pbf", history=TIE_HIST)
    # Input order: P starts 10, ends 15; Q starts 15, ends 16.
    assert res.jobs[5].start == pytest.approx(10.0)
    assert res.jobs[3].start == pytest.approx(15.0)


BF_HIST = [("c", 1, 30.0), ("a", 2, 2.0), ("b", 1, 5.0)]


def bf_jobs():
    # R (c,1 GPU) pred 30, runs 0..20 (true), predicted end 0+30 = 30.
    # H (a,2 GPU) pred 2 -> GPU time 4. S (b,1 GPU) pred 5 -> GPU time 5 (behind H).
    # S has true duration 50 and a huge est (ignored by PBF).
    return [Job(0, 0.0, 1, 20.0, user="c"),
            Job(1, 1.0, 2, 4.0, user="a"),            # H
            Job(2, 2.0, 1, 50.0, est=1000.0, user="b")]  # S


def test_r23_backfill_on_predictions():
    res = run(bf_jobs(), policy="pbf", history=BF_HIST)
    # t=1: H blocked; shadow = R predicted end 30.
    # t=2: S fits on the free GPU and 2 + 5 = 7 <= 30 -> backfilled at 2, ends 52.
    #      (With the true duration 50: 52 > 30, it would not be backfilled.)
    assert res.jobs[2].start == pytest.approx(2.0)
    assert res.jobs[2].end == pytest.approx(52.0)
    # H waits for S: starts 52, ends 56.
    assert res.jobs[1].start == pytest.approx(52.0)
    assert res.jobs[1].end == pytest.approx(56.0)


def test_r24_pbf_backfill_reserved_head_delay():
    res = run(bf_jobs(), policy="pbf", history=BF_HIST)
    # H: first shadow 30 (computed at t=1); start 52 -> head_delay 22.
    assert res.jobs[1].reserved == pytest.approx(30.0)
    assert res.jobs[1].head_delay == pytest.approx(22.0)
    assert res.jobs[1].pred == pytest.approx(2.0)
    assert res.jobs[0].pred == pytest.approx(30.0)
    assert res.jobs[2].pred == pytest.approx(5.0)
    # S was backfilled, never the blocked head.
    assert res.jobs[2].reserved is None and res.jobs[2].head_delay is None
    assert res.metrics["head_delayed"] == 1


@pytest.mark.parametrize("s_pred, s_start, h_start", [
    # startup_s = 1. R: start 0, true end 0+1+20 = 21; predicted end = 0 + 30 = 30 (no startup added).
    # Shadow for H = 30.
    (28.0, 2.0, 53.0),  # 2 + 28 = 30 <= 30 -> S backfilled at 2, ends 2+1+50 = 53; H starts 53.
    (29.0, 21.0 + 1.0 + 4.0, 21.0),  # 2 + 29 = 31 > 30 -> not backfilled. t=21 R ends, both GPUs
                                     # free: H (head) starts 21, ends 21+1+4 = 26; S starts 26.
])
def test_r23_backfill_boundary_no_extra_startup(s_pred, s_start, h_start):
    hist = [("c", 1, 30.0), ("a", 2, 2.0), ("b", 1, s_pred)]
    res = run(bf_jobs(), policy="pbf", history=hist, startup_s=1.0)
    assert res.jobs[2].start == pytest.approx(s_start)
    assert res.jobs[1].start == pytest.approx(h_start)


def test_r23_pbf_rejected_job_does_not_block():
    # 3 GPUs on a 1 x 2 cluster: R4 reject. The other job runs normally.
    jobs = [Job(1, 0.0, 3, 5.0, user="a"), Job(2, 1.0, 1, 2.0, user="a")]
    res = run(jobs, policy="pbf")
    assert res.rejected == [1]
    assert res.jobs[2].start == pytest.approx(1.0)
    assert res.jobs[2].end == pytest.approx(3.0)


def test_pbf_invariants_wait_jct_and_i4():
    res = run(order_jobs(), policy="pbf", history=ORDER_HIST, startup_s=0.5)
    durs = {0: 10.0, 1: 5.0, 2: 5.0, 3: 2.0}
    arrs = {0: 0.0, 1: 1.0, 2: 1.0, 3: 1.0}
    for i, rec in res.jobs.items():
        assert rec.start >= arrs[i]                                  # I2
        assert rec.end - rec.start == pytest.approx(0.5 + durs[i])   # I4
        assert rec.wait == pytest.approx(rec.start - arrs[i])        # R12
        assert rec.jct == pytest.approx(rec.end - arrs[i])           # R12


# ---------------------------------------------------------------------------
# R11 clarified (backfill uses start + startup_s + est) and R24 for backfill
# ---------------------------------------------------------------------------

def est_bf_jobs(s_est=25.0):
    # R: 1 GPU, true 20, est 30 -> predicted end 0+0+30 = 30.
    # H: 2 GPU. S: 1 GPU, true 50, est s_est.
    return [Job(0, 0.0, 1, 20.0, est=30.0),
            Job(1, 1.0, 2, 4.0, est=4.0),
            Job(2, 2.0, 1, 50.0, est=s_est)]


def test_r11_shadow_uses_predicted_end_from_est():
    res = run(est_bf_jobs(), policy="backfill")
    # Shadow = 30 (from est, not true end 20). S: 2 + 25 = 27 <= 30 -> backfilled at 2, ends 52.
    # (With true remaining time the shadow would be 20 and 27 > 20 -> no backfill.)
    assert res.jobs[2].start == pytest.approx(2.0)
    assert res.jobs[1].start == pytest.approx(52.0)


def test_r24_backfill_records():
    res = run(est_bf_jobs(), policy="backfill")
    # H: first shadow 30, start 52 -> head_delay 22.
    assert res.jobs[1].reserved == pytest.approx(30.0)
    assert res.jobs[1].head_delay == pytest.approx(22.0)
    # pred is pbf only -> None for backfill.
    for i in range(3):
        assert res.jobs[i].pred is None
    assert res.jobs[0].reserved is None and res.jobs[0].head_delay is None
    assert res.jobs[2].reserved is None and res.jobs[2].head_delay is None
    assert res.metrics["head_delayed"] == 1


@pytest.mark.parametrize("s_est, s_start, h_start", [
    # startup_s = 1. R predicted end = 0 + 1 + 30 = 31 = shadow. R true end 0+1+20 = 21.
    (28.0, 2.0, 53.0),   # 2 + 1 + 28 = 31 <= 31 -> backfilled; S ends 2+1+50 = 53; H starts 53.
    (29.0, 26.0, 21.0),  # 2 + 1 + 29 = 32 > 31 -> waits. t=21 R ends: H starts 21, ends 26; S starts 26.
])
def test_r11_backfill_boundary_with_startup(s_est, s_start, h_start):
    res = run(est_bf_jobs(s_est), policy="backfill", startup_s=1.0)
    assert res.jobs[2].start == pytest.approx(s_start)
    assert res.jobs[1].start == pytest.approx(h_start)


def past_jobs():
    # R: 1 GPU, true 20, est 5 -> predicted end 5. H arr 10 (2 GPU), S arr 11 (1 GPU, est 1).
    return [Job(0, 0.0, 1, 20.0, est=5.0),
            Job(1, 10.0, 2, 4.0, est=4.0),
            Job(2, 11.0, 1, 3.0, est=1.0)]


def test_r11_overrun_job_blocks_backfill():
    res = run(past_jobs(), policy="backfill")
    # At t=11 shadow = 5 (past). S: 11 + 1 = 12 > 5 -> no backfill.
    # t=20 R ends: H starts 20 (ends 24); S starts 24.
    assert res.jobs[1].start == pytest.approx(20.0)
    assert res.jobs[2].start == pytest.approx(24.0)


def test_r24_reserved_can_be_past_predicted_end():
    res = run(past_jobs(), policy="backfill")
    # R11 clarified: predicted end 0+5 = 5 is in the past at t=10; shadow = 5 -> reserved 5.
    # head_delay = 20 - 5 = 15.
    assert res.jobs[1].reserved == pytest.approx(5.0)
    assert res.jobs[1].head_delay == pytest.approx(15.0)
    assert res.metrics["head_delayed"] == 1


def test_r24_reserved_is_first_shadow_not_latest():
    # R1: true 10, est 10. R2: true 3, est 20. Both start at 0 on the two GPUs.
    # H (2 GPU) arr 1: needs both GPUs -> shadow = max(10, 20) = 20 (first).
    # t=3 R2 ends; H still blocked; new shadow would be 10. reserved must stay 20.
    # t=10 R1 ends: H starts 10 -> head_delay max(0, 10-20) = 0.
    jobs = [Job(0, 0.0, 1, 10.0, est=10.0),
            Job(1, 0.0, 1, 3.0, est=20.0),
            Job(2, 1.0, 2, 2.0, est=2.0)]
    res = run(jobs, policy="backfill")
    assert res.jobs[2].start == pytest.approx(10.0)
    assert res.jobs[2].reserved == pytest.approx(20.0)
    assert res.jobs[2].head_delay == pytest.approx(0.0)
    assert res.metrics["head_delayed"] == 0


def test_r24_exact_estimates_give_zero_delay_one_gpu_head():
    # R1 est=dur=5, R2 est=dur=8 on the two GPUs. H (1 GPU) arr 1: earliest fit = 5.
    jobs = [Job(0, 0.0, 1, 5.0), Job(1, 0.0, 1, 8.0), Job(2, 1.0, 1, 1.0)]
    res = run(jobs, policy="backfill")
    assert res.jobs[2].reserved == pytest.approx(5.0)
    assert res.jobs[2].start == pytest.approx(5.0)
    assert res.jobs[2].head_delay == pytest.approx(0.0)
    assert res.metrics["head_delayed"] == 0
