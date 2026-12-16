"""v6 tests (REQUIREMENTS.md R30, Kueue-style BestEffortFIFO). Written before the code; expected values worked by hand."""
from gpusim import Job, simulate


class Fake:
    """Records every call; must never be asked under befifo."""
    def __init__(self):
        self.asked, self.added = [], []

    def predict(self, job):
        self.asked.append(job.id)
        return 1.0

    def add(self, job, runtime):
        self.added.append(job.id)


def se(r, k):
    return (r.jobs[k].start, r.jobs[k].end)


def test_R30_blocked_head_does_not_block_later_job_that_fits():
    # 1 server x 2 GPUs. A (t0, 1 GPU, 10 s) runs 0-10.
    # t1: B (2 GPUs, 2 s) is head and blocked (1 GPU free); C (1 GPU, 20 s) fits.
    # FIFO: C waits behind B -> B 10-12, C 12-32.
    # Backfill (est = duration): shadow = 10; C: 1 + 20 = 21 > 10 -> not backfilled -> same as FIFO.
    # BestEffortFIFO: C starts at once 1-21 (no reservation); B needs both GPUs -> waits for C: B 21-23.
    jobs = lambda: [Job("A", 0, 1, 10, est=10), Job("B", 1, 2, 2, est=2), Job("C", 1, 1, 20, est=20)]
    f = simulate(jobs(), 1, 2, policy="fifo")
    b = simulate(jobs(), 1, 2, policy="backfill")
    e = simulate(jobs(), 1, 2, policy="befifo")
    assert se(f, "B") == (10, 12) and se(f, "C") == (12, 32)
    assert se(b, "B") == (10, 12) and se(b, "C") == (12, 32)
    assert se(e, "A") == (0, 10) and se(e, "C") == (1, 21) and se(e, "B") == (21, 23)
    assert e.jobs["B"].wait == 20                                 # head delayed: no reservation (R30.3)
    assert e.jobs["B"].reserved is None and e.jobs["B"].head_delay is None
    assert e.metrics["head_delayed"] == 0


def test_R30_later_jobs_keep_arrival_order_not_runtime_order():
    # 1 server x 4 GPUs. A (t0, 3 GPUs, 10 s) runs 0-10; 1 GPU free.
    # t1: B (4 GPUs, 1 s) head, blocked. C (1 GPU, 5 s) arrived before D (1 GPU, 1 s).
    # Arrival order: C takes the free GPU 1-6; D does not fit and waits (it does not jump C although shorter).
    # t6: C ends; B still blocked (A holds 3 GPUs); D fits -> 6-7. t10: A ends; B 10-11.
    jobs = [Job("A", 0, 3, 10), Job("B", 1, 4, 1), Job("C", 1, 1, 5), Job("D", 1, 1, 1)]
    e = simulate(jobs, 1, 4, policy="befifo")
    assert se(e, "C") == (1, 6) and se(e, "D") == (6, 7) and se(e, "B") == (10, 11)


def test_R30_several_later_jobs_start_at_the_same_moment():
    # 1 server x 4 GPUs. A (t0, 2 GPUs, 10 s); 2 GPUs free.
    # t1: B (4 GPUs, 1 s) blocked; C (1 GPU, 5 s) and D (1 GPU, 3 s) both fit -> both start at 1.
    # C 1-6, D 1-4; B needs all 4 GPUs -> after A ends: B 10-11.
    jobs = [Job("A", 0, 2, 10), Job("B", 1, 4, 1), Job("C", 1, 1, 5), Job("D", 1, 1, 3)]
    e = simulate(jobs, 1, 4, policy="befifo")
    assert se(e, "C") == (1, 6) and se(e, "D") == (1, 4) and se(e, "B") == (10, 11)


def test_R30_uses_no_runtime_information():
    # Same jobs as the first test but no est, a history and a predictor given: befifo must ignore them all.
    jobs = [Job("A", 0, 1, 10, user="u"), Job("B", 1, 2, 2, user="u"), Job("C", 1, 1, 20, user="u")]
    p = Fake()
    hist = [("u", 1, 999.0)]
    e = simulate(jobs, 1, 2, policy="befifo", predictor=p, history=hist, online=True)
    assert se(e, "C") == (1, 21) and se(e, "B") == (21, 23)
    assert p.asked == [] and p.added == []
    assert hist == [("u", 1, 999.0)]
    assert all(e.jobs[k].pred is None for k in "ABC")


def test_R30_head_that_fits_starts_first_as_fifo():
    # 1 server x 2 GPUs, nothing running. t0: A (2 GPUs, 3 s) then B (1 GPU, 1 s), same arrival.
    # A is head and fits -> A 0-3; B 3-4 (no jump when the head is not blocked).
    jobs = [Job("A", 0, 2, 3), Job("B", 0, 1, 1)]
    e = simulate(jobs, 1, 2, policy="befifo")
    assert se(e, "A") == (0, 3) and se(e, "B") == (3, 4)


# ---------- R31 qssf_be: predicted GPU-time order + BestEffort fill ----------
class Table:
    """Predicts a fixed value per job id; records calls (as test_online_qssf.Fake)."""
    def __init__(self, table):
        self.table, self.asked, self.added = table, [], []

    def predict(self, job):
        self.asked.append(job.id)
        return self.table[job.id]

    def add(self, job, runtime):
        self.added.append((job.id, runtime))


def test_R31_fills_without_reservation_where_pbf_and_qssf_wait():
    # 1 server x 2 GPUs. A (t0, 1 GPU, 10 s, pred 10) runs 0-10.
    # t1: B (2 GPUs, 2 s, pred 1 -> GPU time 2), C (1 GPU, 20 s, pred 20 -> GPU time 20). Order B, C; B blocked.
    # PBF: shadow = 0 + 10 = 10; C: 1 + 20 = 21 > 10 -> no backfill -> B 10-12, C 12-32. QSSF: same.
    # qssf_be: C fits -> 1-21; B needs both GPUs -> 21-23.
    jobs = lambda: [Job("A", 0, 1, 10), Job("B", 1, 2, 2), Job("C", 1, 1, 20)]
    preds = {"A": 10.0, "B": 1.0, "C": 20.0}
    p = simulate(jobs(), 1, 2, policy="pbf", predictor=Table(preds))
    q = simulate(jobs(), 1, 2, policy="qssf", predictor=Table(preds))
    t = Table(preds)
    h = simulate(jobs(), 1, 2, policy="qssf_be", predictor=t)
    assert se(p, "B") == (10, 12) and se(p, "C") == (12, 32)
    assert se(q, "B") == (10, 12) and se(q, "C") == (12, 32)
    assert se(h, "A") == (0, 10) and se(h, "C") == (1, 21) and se(h, "B") == (21, 23)
    assert h.jobs["B"].reserved is None and h.jobs["B"].head_delay is None and h.metrics["head_delayed"] == 0
    assert [h.jobs[k].pred for k in "ABC"] == [10.0, 1.0, 20.0]          # R24
    assert t.asked == ["A", "B", "C"]                                    # predicted at queue entry
    assert t.added == [("A", 10), ("C", 20), ("B", 2)]                   # learned at finish, in finish order


def test_R31_fill_follows_gpu_time_order_not_arrival():
    # 1 server x 4 GPUs. A (t0, 3 GPUs, 10 s, pred 10) runs 0-10; 1 GPU free.
    # t1: B (4 GPUs, 1 s, pred 1 -> 4), C (1 GPU, 5 s, pred 5 -> 5), D (1 GPU, 1 s, pred 1 -> 1). Order D, B, C.
    # D is head and fits -> 1-2. B blocked; C: no GPU free. t2: D ends; B blocked; C fits -> 2-7.
    # t10: A ends -> B 10-11. (befifo, arrival order, gives C 1-6, D 6-7: see the R30 test.)
    jobs = [Job("A", 0, 3, 10), Job("B", 1, 4, 1), Job("C", 1, 1, 5), Job("D", 1, 1, 1)]
    h = simulate(jobs, 1, 4, policy="qssf_be", predictor=Table({"A": 10.0, "B": 1.0, "C": 5.0, "D": 1.0}))
    assert se(h, "D") == (1, 2) and se(h, "C") == (2, 7) and se(h, "B") == (10, 11)
