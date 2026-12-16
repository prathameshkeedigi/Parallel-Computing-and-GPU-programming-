"""Black-box, requirements-based tests for predictor.predict and policy.decide.

Expected values come only from:
  ../../simulator/REQUIREMENTS.md  (R3, R5, R9, R10, R11)
  ../REQUIREMENTS_POLICY.md        (R18-R21)
  and the interface specification given to the tester.
The implementation source and its own tests were NOT read.
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from policy import decide
from predictor import predict

import copy
import math
import random

import pytest

INF = float("inf")


def J(id, arrival, ngpu, est):
    return {"id": id, "arrival": arrival, "ngpu": ngpu, "est": est}


def simple(result):
    """[(job_dict, gpus)] -> [(id, sorted gpu list)] for comparison."""
    return [(j["id"], list(g)) for j, g in result]


# ---------------------------------------------------------------- R18 predictor

def test_r18_rule1_last5_window():
    # R18.1: alice/1gpu runtimes oldest first = 100,1,2,3,4,5.
    # last 5 = 1,2,3,4,5 -> median 3. (All six would give 3.5.)
    h = [("alice", 1, r) for r in (100, 1, 2, 3, 4, 5)]
    assert predict("alice", 1, h, 999.0) == pytest.approx(3.0)


def test_r18_history_order_matters():
    # R18 "oldest first": runtimes 1,2,3,4,5,100 -> last 5 = 2,3,4,5,100 -> median 4.
    h = [("alice", 1, r) for r in (1, 2, 3, 4, 5, 100)]
    assert predict("alice", 1, h, 999.0) == pytest.approx(4.0)


def test_r18_rule1_even_length_median():
    # R18.1 with 4 jobs: 1,2,3,10 -> median (2+3)/2 = 2.5.
    h = [("alice", 1, r) for r in (1, 2, 3, 10)]
    assert predict("alice", 1, h, 999.0) == pytest.approx(2.5)


def test_r18_rule1_two_jobs_median():
    # R18.1: 4,10 -> (4+10)/2 = 7.
    h = [("alice", 1, 4.0), ("alice", 1, 10.0)]
    assert predict("alice", 1, h, 999.0) == pytest.approx(7.0)


def test_r18_rule1_single_job():
    # R18.1: one job of 42 -> median 42.
    assert predict("alice", 1, [("alice", 1, 42.0)], 999.0) == pytest.approx(42.0)


def test_r18_rule1_ignores_other_users_and_other_ngpu():
    # R18.1 uses only the user's own same-ngpu jobs, last 5 of THEM (not last 5 of history).
    # alice/1: 50, 1, 2, 3, 4, 5 (interleaved with bob/1 and alice/2 noise).
    # last 5 of alice/1 = 1,2,3,4,5 -> median 3.
    h = [("alice", 1, 50), ("bob", 1, 999), ("alice", 1, 1), ("alice", 2, 777),
         ("alice", 1, 2), ("bob", 1, 888), ("alice", 1, 3), ("alice", 1, 4),
         ("bob", 2, 666), ("alice", 1, 5), ("bob", 1, 555)]
    assert predict("alice", 1, h, 999.0) == pytest.approx(3.0)


def test_r18_rule2_same_ngpu_all_jobs_not_last5():
    # R18.2: alice has no 1-gpu job; others' 1-gpu jobs = 100,1,2,3,4,5 (all of them).
    # median of all six = (2+3)/2... sorted 1,2,3,4,5,100 -> (3+4)/2 = 3.5. (Last 5 would give 3.)
    h = [("bob", 1, 100), ("carol", 1, 1), ("bob", 1, 2), ("carol", 1, 3),
         ("bob", 1, 4), ("dave", 1, 5), ("alice", 2, 1000)]
    assert predict("alice", 1, h, 999.0) == pytest.approx(3.5)


def test_r18_rule2_when_user_has_only_other_ngpu():
    # R18.2: alice has 2-gpu jobs only; 1-gpu jobs from bob = 10, 20 -> median 15.
    h = [("bob", 1, 10), ("alice", 2, 1000), ("bob", 1, 20), ("alice", 2, 2000)]
    assert predict("alice", 1, h, 999.0) == pytest.approx(15.0)


def test_r18_rule3_median_all_jobs():
    # R18.3: nobody has ngpu=2; all runtimes 1,2,3,4 -> median 2.5.
    h = [("alice", 1, 1), ("bob", 1, 2), ("carol", 1, 3), ("alice", 1, 4)]
    assert predict("alice", 2, h, 999.0) == pytest.approx(2.5)


def test_r18_rule3_unknown_user():
    # R18.3: new user, ngpu=4 unseen; runtimes 5, 7, 9 -> median 7.
    h = [("a", 1, 5), ("b", 2, 7), ("c", 1, 9)]
    assert predict("zed", 4, h, 999.0) == pytest.approx(7.0)


def test_r18_rule4_default():
    # R18.4: empty history -> default.
    assert predict("alice", 1, [], 123.5) == pytest.approx(123.5)


def test_r18_returns_float_and_does_not_modify_history():
    h = [("alice", 1, 3), ("alice", 1, 5)]
    before = copy.deepcopy(h)
    v = predict("alice", 1, h, 1.0)
    assert isinstance(v, float)
    assert v == pytest.approx(4.0)  # R18.1: (3+5)/2
    assert h == before


# ---------------------------------------------------------------- edge cases (all policies)

@pytest.mark.parametrize("pol", ["fifo", "sjf", "backfill", "pbf"])
def test_empty_queue(pol):
    assert decide([], [0, 1], [], 0.0, pol) == []


@pytest.mark.parametrize("pol", ["fifo", "sjf", "backfill", "pbf"])
def test_no_free_gpus(pol):
    # R3: nothing can start with zero free GPUs.
    q = [J("A", 0, 1, 5), J("B", 1, 1, 1)]
    assert decide(q, [], [(10.0, 1), (20.0, 1)], 0.0, pol) == []


# ---------------------------------------------------------------- R9 FIFO

def test_r9_fifo_two_single_gpu_jobs_lowest_ids():
    # R9 + interface: A takes lowest free GPU 0, B takes 1.
    q = [J("A", 0, 1, 50), J("B", 1, 1, 5)]
    assert simple(decide(q, [0, 1], [], 0.0, "fifo")) == [("A", [0]), ("B", [1])]


def test_r9_fifo_head_of_line_blocking():
    # R9: head A needs 2, only GPU 0 free -> nobody starts, even B (1 GPU).
    q = [J("A", 0, 2, 5), J("B", 1, 1, 5)]
    assert decide(q, [0], [(100.0, 1)], 0.0, "fifo") == []


def test_r9_fifo_two_gpu_head_takes_both():
    # R3/R9: A (2 GPUs) gets [0,1]; B cannot fit afterwards.
    q = [J("A", 0, 2, 5), J("B", 1, 1, 5)]
    assert simple(decide(q, [0, 1], [], 0.0, "fifo")) == [("A", [0, 1])]


def test_r9_fifo_only_gpu1_free():
    q = [J("A", 0, 1, 5)]
    assert simple(decide(q, [1], [(9.0, 1)], 0.0, "fifo")) == [("A", [1])]


def test_free_list_unsorted_lowest_id_first():
    # Interface: lowest-numbered free GPUs (sorted ascending), even if `free` is given as [1,0].
    q = [J("A", 0, 1, 5)]
    assert simple(decide(q, [1, 0], [], 0.0, "fifo")) == [("A", [0])]


def test_r9_fifo_head_never_fits_blocks_all():
    # R9: head A needs 3 GPUs (> 2 in server) -> it does not fit -> nobody starts.
    q = [J("A", 0, 3, 5), J("B", 1, 1, 5)]
    assert decide(q, [0, 1], [], 0.0, "fifo") == []


# ---------------------------------------------------------------- R10 SJF

def test_r10_sjf_shortest_first():
    # R10: order by est: B(5) < A(10). One free GPU -> B.
    q = [J("A", 0, 1, 10), J("B", 1, 1, 5)]
    assert simple(decide(q, [0], [(50.0, 1)], 0.0, "sjf")) == [("B", [0])]


def test_r10_sjf_tie_arrival_order():
    # R10: est tie 5 = 5 -> arrival order -> A.
    q = [J("A", 0, 1, 5), J("B", 1, 1, 5)]
    assert simple(decide(q, [0], [(50.0, 1)], 0.0, "sjf")) == [("A", [0])]


def test_r10_sjf_order_of_starts():
    # R10: est order B(5), C(7), A(10); two free -> B gets 0, C gets 1.
    q = [J("A", 0, 1, 10), J("B", 1, 1, 5), J("C", 2, 1, 7)]
    assert simple(decide(q, [0, 1], [], 0.0, "sjf")) == [("B", [0]), ("C", [1])]


def test_r10_sjf_head_of_line_blocking():
    # R10 = FIFO on est order: B(est 1, 2 GPUs) is head, does not fit in 1 free GPU -> nobody.
    q = [J("A", 0, 1, 10), J("B", 1, 2, 1)]
    assert decide(q, [0], [(50.0, 1)], 0.0, "sjf") == []


def test_r10_sjf_uses_est_not_gpu_time():
    # R10: A est 3 (2 GPUs) < B est 5 -> A first, takes [0,1]; B cannot start.
    q = [J("A", 0, 2, 3), J("B", 1, 1, 5)]
    assert simple(decide(q, [0, 1], [], 0.0, "sjf")) == [("A", [0, 1])]


# ---------------------------------------------------------------- R11 EASY backfill

def test_r11_backfill_basic_and_shadow():
    # Head A (2 GPUs) blocked: free 1, running ends at 100 releases 1 -> 2 free at 100 -> shadow 100.
    # B: 0 + 0 + 40 = 40 <= 100 -> backfills on GPU 0.
    q = [J("A", 0, 2, 50), J("B", 1, 1, 40)]
    info = {}
    assert simple(decide(q, [0], [(100.0, 1)], 0.0, "backfill", info=info)) == [("B", [0])]
    assert info["shadow"] == {"A": pytest.approx(100.0)}


def test_r11_backfill_rejects_long_job():
    # B: 0 + 150 > 100 -> must not start (would delay head).
    q = [J("A", 0, 2, 50), J("B", 1, 1, 150)]
    info = {}
    assert decide(q, [0], [(100.0, 1)], 0.0, "backfill", info=info) == []
    assert info["shadow"] == {"A": pytest.approx(100.0)}


def test_r11_backfill_equality_allowed():
    # R11 uses <=: 0 + 0 + 100 = 100 <= 100 -> starts.
    q = [J("A", 0, 2, 50), J("B", 1, 1, 100)]
    assert simple(decide(q, [0], [(100.0, 1)], 0.0, "backfill")) == [("B", [0])]


def test_r11_backfill_startup_counts_reject():
    # R11: now + startup + est = 0 + 10 + 95 = 105 > 100 -> no.
    q = [J("A", 0, 2, 50), J("B", 1, 1, 95)]
    assert decide(q, [0], [(100.0, 1)], 0.0, "backfill", startup=10.0) == []


def test_r11_backfill_startup_counts_accept():
    # R11: 0 + 10 + 90 = 100 <= 100 -> yes. Running end (100) is already an expected end time.
    q = [J("A", 0, 2, 50), J("B", 1, 1, 90)]
    assert simple(decide(q, [0], [(100.0, 1)], 0.0, "backfill", startup=10.0)) == [("B", [0])]


def test_r11_backfill_nonzero_now():
    # now 20: shadow 100; B: 20 + 80 = 100 <= 100 -> starts; C would be 20+81=101 (not tested here).
    q = [J("A", 0, 2, 50), J("B", 1, 1, 80)]
    assert simple(decide(q, [0], [(100.0, 1)], 20.0, "backfill")) == [("B", [0])]
    q2 = [J("A", 0, 2, 50), J("B", 1, 1, 81)]
    assert decide(q2, [0], [(100.0, 1)], 20.0, "backfill") == []


def test_r11_shadow_several_running():
    # No free GPU; running ends at 50 and 30 (1 GPU each). Head A needs 2.
    # In order of end: t=30 -> 1 free, t=50 -> 2 free -> shadow 50.
    q = [J("A", 0, 2, 5)]
    info = {}
    assert decide(q, [], [(50.0, 1), (30.0, 1)], 0.0, "backfill", info=info) == []
    assert info["shadow"] == {"A": pytest.approx(50.0)}


def test_r11_shadow_first_release_enough():
    # Free 0; running (30,1),(50,1); head A needs 1 -> shadow 30 (first release).
    q = [J("A", 0, 1, 5)]
    info = {}
    assert decide(q, [], [(50.0, 1), (30.0, 1)], 0.0, "backfill", info=info) == []
    assert info["shadow"] == {"A": pytest.approx(30.0)}


def test_r11_shadow_includes_job_started_in_same_call():
    # A starts on GPU 0 (end = 0 + 0 + 10 = 10). Head B (2 GPUs) blocked: 1 free + A's GPU at 10 -> shadow 10.
    # C: 0 + 8 <= 10 -> backfills on GPU 1. D: 0 + 9 fits time-wise but no GPU left -> no.
    q = [J("A", 0, 1, 10), J("B", 1, 2, 5), J("C", 2, 1, 8), J("D", 3, 1, 9)]
    info = {}
    assert simple(decide(q, [0, 1], [], 0.0, "backfill", info=info)) == [("A", [0]), ("C", [1])]
    assert info["shadow"] == {"B": pytest.approx(10.0)}


def test_r11_shadow_same_call_with_startup():
    # startup 2: A ends 0+2+10 = 12 -> shadow(B) = 12. C: 0+2+9 = 11 <= 12 -> starts.
    q = [J("A", 0, 1, 10), J("B", 1, 2, 1), J("C", 2, 1, 9)]
    info = {}
    assert simple(decide(q, [0, 1], [], 0.0, "backfill", startup=2.0, info=info)) == [("A", [0]), ("C", [1])]
    assert info["shadow"] == {"B": pytest.approx(12.0)}
    # C est 11: 0+2+11 = 13 > 12 -> not started.
    q2 = [J("A", 0, 1, 10), J("B", 1, 2, 1), J("C", 2, 1, 11)]
    assert simple(decide(q2, [0, 1], [], 0.0, "backfill", startup=2.0)) == [("A", [0])]


def test_r11_backfill_candidates_in_fifo_order():
    # R11 "FIFO order": B (arrived first, 90 <= 100) is tried before C; only one GPU -> B.
    q = [J("A", 0, 2, 5), J("B", 1, 1, 90), J("C", 2, 1, 10)]
    assert simple(decide(q, [0], [(100.0, 1)], 0.0, "backfill")) == [("B", [0])]


def test_r11_backfill_gang_rule_for_backfilled_job():
    # R3: C needs 2 GPUs, only 1 free -> cannot backfill even though short.
    q = [J("A", 0, 2, 5), J("C", 1, 2, 1)]
    assert decide(q, [0], [(100.0, 1)], 0.0, "backfill") == []


def test_r11_head_never_fits_infinite_shadow():
    # Interface: head needing 3 GPUs never fits -> shadow = inf; then any job that fits now may start.
    # B (1000 s) -> GPU 0, C -> GPU 1.
    q = [J("A", 0, 3, 1), J("B", 1, 1, 1000), J("C", 2, 1, 5)]
    info = {}
    assert simple(decide(q, [0, 1], [], 0.0, "backfill", info=info)) == [("B", [0]), ("C", [1])]
    assert info["shadow"]["A"] == INF and list(info["shadow"]) == ["A"]


def test_r11_two_gpu_backfill_when_head_never_fits():
    q = [J("A", 0, 3, 1), J("B", 1, 2, 5)]
    assert simple(decide(q, [0, 1], [], 0.0, "backfill")) == [("B", [0, 1])]


def test_r11_no_shadow_when_head_not_blocked():
    # Head starts, queue then empty -> interface sets shadow only when the head is still blocked.
    q = [J("A", 0, 1, 5)]
    info = {}
    assert simple(decide(q, [0, 1], [], 0.0, "backfill", info=info)) == [("A", [0])]
    assert info.get("shadow") in (None, {})


# ---------------------------------------------------------------- R19 / R20 / R21 PBF

def test_r19_gpu_time_differs_from_sjf():
    # R19: GPU time A = 2*3 = 6, B = 1*5 = 5 -> B first, GPU 0. A head blocked:
    # 1 free + B's GPU at 0+5 -> shadow 5. Nothing else in queue.
    q = [J("A", 0, 2, 3), J("B", 1, 1, 5)]
    info = {}
    assert simple(decide(q, [0, 1], [], 0.0, "pbf", info=info)) == [("B", [0])]
    assert info["shadow"] == {"A": pytest.approx(5.0)}


def test_r19_tie_arrival_order():
    # R19: A = 2*2 = 4, B = 1*4 = 4 tie -> arrival order -> A first, takes [0,1]. B: no GPU.
    q = [J("A", 0, 2, 2), J("B", 1, 1, 4)]
    assert simple(decide(q, [0, 1], [], 0.0, "pbf")) == [("A", [0, 1])]


def test_r19_head_by_gpu_time_blocks_fifo_head():
    # R19: B = 2*10 = 20 < A = 1*50 = 50 -> B is head; blocked (1 free); shadow = 30 (running ends 30).
    # A: 0 + 50 > 30 -> may not backfill. Result: nothing. (FIFO backfill would start A.)
    q = [J("A", 0, 1, 50), J("B", 1, 2, 10)]
    info = {}
    assert decide(q, [0], [(30.0, 1)], 0.0, "pbf", info=info) == []
    assert info["shadow"] == {"B": pytest.approx(30.0)}


def test_r20_backfill_candidates_in_gpu_time_order():
    # Order: A = 2*10 = 20, C = 80, B = 90. A blocked, shadow 100.
    # Next in PBF order is C: 0 + 80 <= 100 -> C gets GPU 0. (FIFO backfill would pick B.)
    q = [J("A", 0, 2, 10), J("B", 1, 1, 90), J("C", 2, 1, 80)]
    info = {}
    assert simple(decide(q, [0], [(100.0, 1)], 0.0, "pbf", info=info)) == [("C", [0])]
    assert info["shadow"] == {"A": pytest.approx(100.0)}


def test_r20_equality_and_reject_nonzero_now():
    # now 10, shadow 40. A = 2*5 = 10 head; B = 30. B: 10 + 30 = 40 <= 40 -> starts.
    q = [J("A", 0, 2, 5), J("B", 1, 1, 30)]
    assert simple(decide(q, [0], [(40.0, 1)], 10.0, "pbf")) == [("B", [0])]
    # B est 31 -> GPU time 31; 10 + 31 = 41 > 40 -> no.
    q2 = [J("A", 0, 2, 5), J("B", 1, 1, 31)]
    assert decide(q2, [0], [(40.0, 1)], 10.0, "pbf") == []


def test_r19_r21_two_starts_then_shadow():
    # GPU times: A = 2*3 = 6, B = 4, C = 3 -> order C, B, A.
    # C -> GPU 0 (ends 3), B -> GPU 1 (ends 4), A blocked: GPUs free at 3 (1) and 4 (2) -> shadow 4.
    q = [J("A", 0, 2, 3), J("B", 1, 1, 4), J("C", 2, 1, 3)]
    info = {}
    assert simple(decide(q, [0, 1], [], 0.0, "pbf", info=info)) == [("C", [0]), ("B", [1])]
    assert info["shadow"] == {"A": pytest.approx(4.0)}


def test_r20_head_never_fits():
    # A = 3*1 = 3 head, never fits -> shadow inf; B = 10 starts on GPU 0.
    q = [J("A", 0, 3, 1), J("B", 1, 1, 10)]
    info = {}
    assert simple(decide(q, [0, 1], [], 0.0, "pbf", info=info)) == [("B", [0])]
    assert info["shadow"]["A"] == INF


def test_r21_shadow_two_gpu_running_job():
    # No free GPU; one running 2-GPU job ends at 80. Head A (1 GPU): shadow 80.
    q = [J("A", 0, 1, 5)]
    info = {}
    assert decide(q, [], [(80.0, 2)], 0.0, "pbf", info=info) == []
    assert info["shadow"] == {"A": pytest.approx(80.0)}


# ---------------------------------------------------------------- inputs unchanged

@pytest.mark.parametrize("pol", ["fifo", "sjf", "backfill", "pbf"])
def test_inputs_not_modified(pol):
    q = [J("A", 0, 2, 50), J("B", 1, 1, 40), J("C", 2, 1, 5)]
    free = [1, 0]
    running = [(100.0, 1)]
    qc, fc, rc = copy.deepcopy(q), list(free), list(running)
    decide(q, free, running, 0.0, pol, startup=1.0, info={})
    assert q == qc and free == fc and running == rc


# ---------------------------------------------------------------- randomized property test

def _order(queue, pol):
    if pol in ("fifo", "backfill"):
        return list(queue)
    if pol == "sjf":
        return sorted(queue, key=lambda j: j["est"])          # stable -> arrival ties (R10)
    return sorted(queue, key=lambda j: j["ngpu"] * j["est"])  # stable -> arrival ties (R19)


def _shadow(need, nfree, ends):
    """Interface definition: earliest end time at which free + released >= need; inf if never."""
    if need <= nfree:
        return None
    have = nfree
    for t, n in sorted(ends):
        have += n
        if have >= need:
            return t
    return INF


@pytest.mark.parametrize("seed", range(5))
def test_random_properties(seed):
    rng = random.Random(seed)
    for case in range(100):
        pol = rng.choice(["fifo", "sjf", "backfill", "pbf"])
        now = rng.choice([0.0, 5.0, 37.5])
        startup = 0.0 if pol == "pbf" else rng.choice([0.0, 0.0, 2.0])
        nbusy = rng.choice([0, 1, 2])
        free = sorted(rng.sample([0, 1], 2 - nbusy))
        if rng.random() < 0.3:
            free = list(reversed(free))
        running = []
        if nbusy == 2 and rng.random() < 0.5:
            running = [(now + rng.randint(1, 60), 2)]
        else:
            running = [(now + rng.randint(1, 60), 1) for _ in range(nbusy)]
        n = rng.randint(0, 6)
        queue = [J("j%d" % i, float(i), rng.choice([1, 1, 2, 2, 3]) if rng.random() < 0.1 else rng.choice([1, 2]),
                   float(rng.randint(1, 80))) for i in range(n)]
        qc, fc, rc = copy.deepcopy(queue), list(free), list(running)
        info = {}
        res = decide(queue, free, running, now, pol, startup=startup, info=info)
        ctx = (seed, case, pol, now, startup, free, running, queue, simple(res))

        # inputs unchanged
        assert queue == qc and free == fc and running == rc, ctx

        # each job at most once, from the queue
        ids = [j["id"] for j, _ in res]
        assert len(ids) == len(set(ids)), ctx
        assert set(ids) <= {j["id"] for j in queue}, ctx

        # R3 gang + interface GPU assignment: exactly ngpu ids, disjoint, from free, lowest first
        avail = sorted(free)
        for j, g in res:
            g = list(g)
            assert len(g) == j["ngpu"], ctx
            assert g == avail[:j["ngpu"]], ctx
            avail = avail[j["ngpu"]:]

        order = _order(queue, pol)
        started = set(ids)
        # leading prefix (in policy order) that was started
        k = 0
        while k < len(order) and order[k]["id"] in started:
            k += 1
        prefix_ids = [j["id"] for j in order[:k]]
        assert ids[:k] == prefix_ids, ctx  # in-order jobs are started first, in order

        used_by_prefix = sum(j["ngpu"] for j in order[:k])
        nfree_after_prefix = len(free) - used_by_prefix

        if pol in ("fifo", "sjf"):
            # R9/R10: only a prefix starts, and the prefix is maximal (head started while it fits)
            assert len(ids) == k, ctx
            if k < len(order):
                assert order[k]["ngpu"] > nfree_after_prefix, ctx
        else:
            if k < len(order):
                head = order[k]
                assert head["ngpu"] > nfree_after_prefix, ctx  # head blocked
                ends = list(running) + [(now + startup + j["est"], j["ngpu"]) for j in order[:k]]
                sh = _shadow(head["ngpu"], nfree_after_prefix, ends)
                assert "shadow" in info and head["id"] in info["shadow"], ctx
                got = info["shadow"][head["id"]]
                if sh == INF:
                    assert got == INF, ctx
                else:
                    assert got == pytest.approx(sh), ctx
                # R11/R20: out-of-order jobs must end by the shadow time
                for j, _ in res[k:]:
                    assert now + startup + j["est"] <= sh + 1e-9, ctx
                # out-of-order jobs are tried in policy order
                pos = {j["id"]: i for i, j in enumerate(order)}
                later = [pos[i] for i in ids[k:]]
                assert later == sorted(later), ctx
            else:
                assert len(ids) == k, ctx
