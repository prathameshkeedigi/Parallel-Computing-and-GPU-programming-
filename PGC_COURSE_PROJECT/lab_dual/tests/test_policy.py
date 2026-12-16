"""Scheduling decisions of the real 2-GPU scheduler, derived from simulator/REQUIREMENTS.md R3, R9-R11.
Expected values are worked out by hand in the comments (written before policy.py)."""
from policy import decide

J = lambda i, arr, n, est: {"id": i, "arrival": arr, "ngpu": n, "est": est}

def test_R3_R9_fifo_head_blocks():
    # 1 GPU free (gpu 1); head A needs 2 -> nobody starts, even B (1 GPU) behind it.
    assert decide([J("A", 0, 2, 5), J("B", 1, 1, 1)], free=[1], running=[(10, 1)], now=2, policy="fifo") == []

def test_R9_fifo_starts_in_order_lowest_gpus():
    # both free; A (1 GPU) -> gpu 0, B (1 GPU) -> gpu 1, C waits.
    out = decide([J("A", 0, 1, 5), J("B", 1, 1, 5), J("C", 2, 1, 5)], free=[0, 1], running=[], now=2, policy="fifo")
    assert [(j["id"], g) for j, g in out] == [("A", [0]), ("B", [1])]

def test_R3_gang_takes_both():
    out = decide([J("A", 0, 2, 5)], free=[0, 1], running=[], now=0, policy="fifo")
    assert [(j["id"], g) for j, g in out] == [("A", [0, 1])]

def test_R10_sjf_orders_by_est_with_head_blocking():
    # order by est: C(1 s, 2 GPU), B(2 s, 1 GPU), A(10 s, 1 GPU). C fits both GPUs -> starts; then none free.
    out = decide([J("A", 0, 1, 10), J("B", 1, 1, 2), J("C", 2, 2, 1)], free=[0, 1], running=[], now=3, policy="sjf")
    assert [(j["id"], g) for j, g in out] == [("C", [0, 1])]

def test_R10_sjf_tie_keeps_arrival_order():
    out = decide([J("A", 0, 1, 4), J("B", 1, 1, 4)], free=[0], running=[], now=1, policy="sjf")
    assert [j["id"] for j, _ in out] == ["A"]

def test_R11_backfill_fills_gap():
    # gpu 0 busy until 10; head A needs 2 -> shadow = 10. B (1 GPU, est 3): 0 + 3 <= 10 -> starts on gpu 1.
    out = decide([J("A", 0, 2, 5), J("B", 0, 1, 3)], free=[1], running=[(10, 1)], now=0, policy="backfill")
    assert [(j["id"], g) for j, g in out] == [("B", [1])]

def test_R11_backfill_never_delays_head():
    # B est 12: 0 + 12 > 10 -> not allowed.
    assert decide([J("A", 0, 2, 5), J("B", 0, 1, 12)], free=[1], running=[(10, 1)], now=0, policy="backfill") == []

def test_R11_backfill_counts_startup():
    # startup 3.5: B est 7 -> 0 + 3.5 + 7 = 10.5 > 10 -> not allowed; est 6 -> 9.5 <= 10 -> allowed.
    assert decide([J("A", 0, 2, 5), J("B", 0, 1, 7)], free=[1], running=[(10, 1)], now=0, policy="backfill", startup=3.5) == []
    out = decide([J("A", 0, 2, 5), J("B", 0, 1, 6)], free=[1], running=[(10, 1)], now=0, policy="backfill", startup=3.5)
    assert [j["id"] for j, _ in out] == ["B"]

def test_inputs_not_modified():
    q, f = [J("A", 0, 1, 5)], [0, 1]
    decide(q, free=f, running=[], now=0, policy="fifo")
    assert len(q) == 1 and f == [0, 1]
