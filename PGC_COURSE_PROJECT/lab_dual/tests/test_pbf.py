"""R19-R21 (REQUIREMENTS_POLICY.md). 'est' holds the prediction for PBF. Expected values computed by hand."""
from policy import decide

J = lambda i, arr, n, est: {"id": i, "arrival": arr, "ngpu": n, "est": est}

def test_R19_orders_by_gpu_time_not_runtime():
    # A: 1 GPU x 5 s = 5 GPU-s; B: 2 GPU x 4 s = 8 GPU-s. PBF -> A first (5 < 8); SJF would pick B (4 < 5).
    q = [J("B", 0, 2, 4), J("A", 1, 1, 5)]
    pbf = decide(q, free=[0, 1], running=[], now=1, policy="pbf")
    sjf = decide(q, free=[0, 1], running=[], now=1, policy="sjf")
    assert [(j["id"], g) for j, g in pbf] == [("A", [0])]
    assert [(j["id"], g) for j, g in sjf] == [("B", [0, 1])]

def test_R19_tie_keeps_arrival_order():
    out = decide([J("A", 0, 1, 6), J("B", 1, 2, 3)], free=[0], running=[], now=1, policy="pbf")   # 6 = 6 GPU-s
    assert [j["id"] for j, _ in out] == ["A"]

def test_R20_backfill_on_prediction():
    # gpu 0 busy, predicted end 10. Order: A (2x1=2 GPU-s) then B (1x3=3). A blocked -> shadow 10.
    # B: 0 + 3 <= 10 -> starts on gpu 1.
    info = {}
    out = decide([J("A", 0, 2, 1), J("B", 0, 1, 3)], free=[1], running=[(10, 1)], now=0, policy="pbf", info=info)
    assert [(j["id"], g) for j, g in out] == [("B", [1])]
    assert info["shadow"] == {"A": 10}

def test_R20_no_backfill_if_predicted_too_long():
    # B predicted 12: 0 + 12 > 10 -> not allowed.
    assert decide([J("A", 0, 2, 1), J("B", 0, 1, 12)], free=[1], running=[(10, 1)], now=0, policy="pbf") == []

def test_R21_shadow_recorded_for_plain_backfill_too():
    info = {}
    decide([J("A", 0, 2, 5), J("B", 0, 1, 3)], free=[1], running=[(10, 1)], now=0, policy="backfill", info=info)
    assert info["shadow"] == {"A": 10}

def test_R19_head_started_jobs_count_in_shadow():
    # both free. Order: A (1x2=2), C (2x2=4), B (1x5=5). A starts on gpu 0 (predicted end 0+2=2).
    # C needs 2, 1 free -> blocked; shadow = 2 (A frees). B: 0 + 5 > 2 -> no backfill.
    info = {}
    out = decide([J("A", 0, 1, 2), J("B", 0, 1, 5), J("C", 0, 2, 2)], free=[0, 1], running=[], now=0,
                 policy="pbf", info=info)
    assert [(j["id"], g) for j, g in out] == [("A", [0])]
    assert info["shadow"] == {"C": 2}
