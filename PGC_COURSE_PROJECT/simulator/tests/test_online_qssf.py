"""v5 tests (REQUIREMENTS.md R28, R29, R24 extended). Written before the code; expected values worked by hand."""
from gpusim import Job, simulate


class Fake:
    """Predicts a fixed value per job id; records calls."""
    def __init__(self, table):
        self.table, self.added, self.asked = table, [], []

    def predict(self, job):
        self.asked.append(job.id)
        return self.table[job.id]

    def add(self, job, runtime):
        self.added.append((job.id, runtime))


def se(r, k):
    return (r.jobs[k].start, r.jobs[k].end)


# ---------- R29 QSSF: GPU-time order, no backfill ----------
def test_R29_qssf_does_not_backfill_where_pbf_does():
    # 1 server x 2 GPUs. A (t0, 1 GPU, 10 s, pred 10) runs on one GPU.
    # t1: B (2 GPUs, 2 s, pred 1 -> GPU time 2) and C (1 GPU, 5 s, pred 5 -> GPU time 5). Order B, C.
    # B blocked (1 GPU free). PBF: shadow = 0 + 10 = 10; C: 1 + 5 = 6 <= 10 -> C 1-6, B 10-12.
    # QSSF: no backfill -> C waits behind B: A ends 10, B 10-12, C 12-17.
    jobs = lambda: [Job("A", 0, 1, 10, user="u"), Job("B", 1, 2, 2, user="u"), Job("C", 1, 1, 5, user="u")]
    preds = {"A": 10.0, "B": 1.0, "C": 5.0}
    p = simulate(jobs(), 1, 2, policy="pbf", predictor=Fake(preds))
    q = simulate(jobs(), 1, 2, policy="qssf", predictor=Fake(preds))
    assert se(p, "C") == (1, 6) and se(p, "B") == (10, 12)
    assert se(q, "B") == (10, 12) and se(q, "C") == (12, 17)
    assert [q.jobs[k].pred for k in "ABC"] == [10.0, 1.0, 5.0]         # R24 extended
    assert q.jobs["C"].reserved is None                                  # no reservation without backfill


def test_R29_qssf_orders_by_gpu_time_and_learns_at_finish():
    # 1 server x 2 GPUs. A (t0, 2 GPUs, 5 s) runs 0-5.
    # t1: B (2 GPUs, 2 s, pred 3 -> GPU time 6), C (1 GPU, 4 s, pred 5 -> GPU time 5). QSSF order C, B.
    # t5: C starts (1 GPU); B needs 2 -> blocked, no backfill. C 5-9, B 9-11.
    f = Fake({"A": 5.0, "B": 3.0, "C": 5.0})
    jobs = [Job("A", 0, 2, 5, user="u"), Job("B", 1, 2, 2, user="u"), Job("C", 1, 1, 4, user="u")]
    r = simulate(jobs, 1, 2, policy="qssf", predictor=f)
    assert se(r, "C") == (5, 9) and se(r, "B") == (9, 11)
    assert f.added == [("A", 5), ("C", 4), ("B", 2)]                    # learns end - start, finish order
    assert sorted(f.asked) == ["A", "B", "C"]


def test_R29_qssf_with_R18_history():
    # 1 GPU, no predictor -> R18 from history. History u:[8], v:[2]. A (t0, u, 3 s) runs 0-3 (pred 8).
    # t1: B (u, 1 s), C (v, 1 s). preds at t1: B = median[8] = 8, C = median[2] = 2 -> C 3-4, B 4-5.
    jobs = [Job("A", 0, 1, 3, user="u"), Job("B", 1, 1, 1, user="u"), Job("C", 1, 1, 1, user="v")]
    r = simulate(jobs, policy="qssf", history=[("u", 1, 8.0), ("v", 1, 2.0)])
    assert [r.jobs[k].pred for k in "ABC"] == [8.0, 8.0, 2.0]
    assert se(r, "C") == (3, 4) and se(r, "B") == (4, 5)


# ---------- R28 online SJF ----------
def test_R28_online_sjf_orders_by_pred_not_est():
    # Same jobs as the QSSF test above, B has est 100. 1 server x 2 GPUs.
    # Offline SJF (est): C (est 4) before B (est 100): C 5-9, B 9-11.
    # Online SJF (pred, runtime not GPU time): B (3) before C (5): B 5-7, C 7-11.
    jobs = lambda: [Job("A", 0, 2, 5, user="u"), Job("B", 1, 2, 2, est=100, user="u"), Job("C", 1, 1, 4, user="u")]
    off = simulate(jobs(), 1, 2, policy="sjf")
    on = simulate(jobs(), 1, 2, policy="sjf", online=True, predictor=Fake({"A": 5.0, "B": 3.0, "C": 5.0}))
    assert se(off, "C") == (5, 9) and se(off, "B") == (9, 11)
    assert se(on, "B") == (5, 7) and se(on, "C") == (7, 11)
    assert on.jobs["B"].pred == 3.0 and off.jobs["B"].pred is None


def test_R28_online_sjf_learns_from_its_own_finishes():
    # 1 GPU, R18 history u:[20], v:[10], w:[5].
    # A (t0, u, 1 s) 0-1; E (t1, u, 1 s) 1-2; D (t2, w, 10 s) 2-12.
    # t3: B (u, 3 s), C (v, 2 s). u's last runtimes now [20, 1, 1] -> pred B = 1; C = 10.
    # Online SJF: B 12-15, C 15-17. (History alone would give B 20 > C 10, i.e. C first.)
    hist = [("u", 1, 20.0), ("v", 1, 10.0), ("w", 1, 5.0)]
    jobs = [Job("A", 0, 1, 1, user="u"), Job("E", 1, 1, 1, user="u"), Job("D", 2, 1, 10, user="w"),
            Job("B", 3, 1, 3, user="u"), Job("C", 3, 1, 2, user="v")]
    r = simulate(jobs, policy="sjf", online=True, history=hist)
    assert (r.jobs["B"].pred, r.jobs["C"].pred) == (1.0, 10.0)
    assert se(r, "B") == (12, 15) and se(r, "C") == (15, 17)
    assert hist == [("u", 1, 20.0), ("v", 1, 10.0), ("w", 1, 5.0)]   # caller's list not modified


# ---------- R28 online backfill ----------
def test_R28_online_backfill_uses_pred_for_shadow_and_fit():
    # 1 server x 2 GPUs, FIFO order. A (t0, 1 GPU, 10 s, pred 10, est 1). t1: B (2 GPUs, 2 s), C (1 GPU, 5 s, est 1).
    # B is the blocked head; shadow = A start + pred = 10 (offline would use est: 0 + 1 = 1).
    # C pred 5: 1 + 5 <= 10 -> backfills, C 1-6; B 10-12.
    # C pred 20: 1 + 20 > 10 -> waits; B 10-12, C 12-17.
    def run(c_pred):
        jobs = [Job("A", 0, 1, 10, est=1, user="u"), Job("B", 1, 2, 2, user="u"), Job("C", 1, 1, 5, est=1, user="u")]
        return simulate(jobs, 1, 2, policy="backfill", online=True,
                        predictor=Fake({"A": 10.0, "B": 2.0, "C": c_pred}))
    short, long_ = run(5.0), run(20.0)
    assert se(short, "C") == (1, 6) and se(short, "B") == (10, 12)
    assert short.jobs["B"].reserved == 10
    assert se(long_, "B") == (10, 12) and se(long_, "C") == (12, 17)


def test_R28_fifo_ignores_online_and_default_is_offline():
    jobs = lambda: [Job("A", 0, 1, 5), Job("B", 1, 1, 2), Job("C", 1, 1, 3)]
    f = Fake({"A": 1, "B": 1, "C": 1})
    a = simulate(jobs(), policy="fifo", online=True, predictor=f)
    b = simulate(jobs(), policy="fifo")
    assert {k: se(a, k) for k in "ABC"} == {k: se(b, k) for k in "ABC"}
    assert all(a.jobs[k].pred is None for k in "ABC") and f.asked == []
    c = simulate(jobs(), policy="sjf", predictor=f)                     # online defaults to False
    assert c.jobs["A"].pred is None and f.asked == []
