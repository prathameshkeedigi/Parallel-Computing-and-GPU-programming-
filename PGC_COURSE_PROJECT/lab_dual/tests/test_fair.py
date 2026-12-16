"""Fair rerun (REQUIREMENTS_POLICY.md v2, R23-R27). Written before the code; expected values worked out by hand."""
import csv, os, pytest
from policy import decide

J = lambda i, arr, n, est: {"id": i, "arrival": arr, "ngpu": n, "est": est}
ids = lambda out: [(j["id"], g) for j, g in out]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results_dual")


# ---------- R23 QSSF ----------
def test_R23_qssf_orders_by_gpu_time():
    # A: 2 GPU x 3 s = 6; B: 1 x 5 = 5 -> B first (gpu 0); A needs 2, only gpu 1 free -> blocked.
    out = decide([J("A", 0, 2, 3), J("B", 1, 1, 5)], free=[0, 1], running=[], now=1, policy="qssf")
    assert ids(out) == [("B", [0])]

def test_R23_qssf_never_backfills():
    # gpu 0 busy until 10; head A (2 GPU x 1 s = 2) blocked; B (1 x 10 = 10) would end at 10 <= shadow 10.
    q = [J("A", 0, 2, 1), J("B", 1, 1, 10)]
    assert ids(decide(q, free=[1], running=[(10, 1)], now=0, policy="pbf")) == [("B", [1])]   # pbf backfills
    info = {}
    assert decide(q, free=[1], running=[(10, 1)], now=0, policy="qssf", info=info) == []      # qssf does not
    assert "shadow" not in info

def test_R23_qssf_tie_keeps_arrival():
    out = decide([J("A", 0, 1, 4), J("B", 1, 2, 2)], free=[0], running=[(9, 1)], now=1, policy="qssf")
    assert ids(out) == [("A", [0])]          # both 4 GPU-s; A arrived first


# ---------- R24 BestEffortFIFO ----------
def test_R24_befifo_arrival_order_ignores_runtime():
    # SJF would pick B and C (est 1); befifo takes A and B by arrival.
    out = decide([J("A", 0, 1, 9), J("B", 1, 1, 1), J("C", 2, 1, 1)], free=[0, 1], running=[], now=2, policy="befifo")
    assert ids(out) == [("A", [0]), ("B", [1])]

def test_R24_befifo_blocked_head_does_not_block_others():
    # head A needs 2, only gpu 1 free. B fits now -> starts although est 100 (no reservation). C: no GPU left.
    info = {}
    out = decide([J("A", 0, 2, 5), J("B", 1, 1, 100), J("C", 2, 1, 1)], free=[1], running=[(10, 1)], now=2,
                 policy="befifo", info=info)
    assert ids(out) == [("B", [1])] and "shadow" not in info

def test_R24_befifo_skips_every_job_that_does_not_fit():
    # A and B need 2, gpu 0 free only -> both wait; C (1 GPU) starts.
    out = decide([J("A", 0, 2, 5), J("B", 1, 2, 5), J("C", 2, 1, 5)], free=[0], running=[(5, 1)], now=2, policy="befifo")
    assert ids(out) == [("C", [0])]

def test_R24_fifo_still_blocks():
    assert decide([J("A", 0, 2, 5), J("C", 2, 1, 5)], free=[0], running=[(5, 1)], now=2, policy="fifo") == []

def test_R23_R24_inputs_not_modified():
    for pol in ("qssf", "befifo"):
        q, f = [J("A", 0, 2, 5), J("B", 1, 1, 1)], [1]
        decide(q, free=f, running=[(10, 1)], now=0, policy=pol)
        assert [j["id"] for j in q] == ["A", "B"] and f == [1]


# ---------- R25 trace safety ----------
from trace_gen import make_trace, load_speed, rows_text, check_then_write, out_name

@pytest.mark.parametrize("seed", [1, 2, 3])
def test_R25_1_reproduces_first_run_traces(seed):
    speed, startup = load_speed(RES)
    trace, history = make_trace(seed, 30, 0.3, 6, speed, startup)
    saved = list(csv.DictReader(open(os.path.join(RES, f"trace_seed{seed}.csv"))))
    hist = list(csv.DictReader(open(os.path.join(RES, f"history_seed{seed}.csv"))))
    assert rows_text(trace) == saved
    assert rows_text([{"user": u, "ngpu": n, "runtime_s": r} for u, n, r in history]) == hist

def test_R25_3_identical_file_is_accepted_and_unchanged(tmp_path):
    p = tmp_path / "t.csv"
    rows = [{"id": "J01", "arrival": 0.0}]
    check_then_write(str(p), rows, [str(p)])
    before = p.read_bytes()
    check_then_write(str(p), rows, [str(p)])
    assert p.read_bytes() == before

def test_R25_3_different_file_stops(tmp_path):
    p = tmp_path / "t.csv"
    check_then_write(str(p), [{"id": "J01", "arrival": 0.0}], [str(p)])
    with pytest.raises(SystemExit):
        check_then_write(str(p), [{"id": "J01", "arrival": 0.5}], [str(p)])
    assert "0.0" in p.read_text()                            # old file kept

def test_R25_3_reference_elsewhere_is_checked(tmp_path):
    ref, out = tmp_path / "ref.csv", tmp_path / "out.csv"
    check_then_write(str(ref), [{"a": 1}], [])
    with pytest.raises(SystemExit):
        check_then_write(str(out), [{"a": 2}], [str(out), str(ref)])
    assert not out.exists()

def test_R25_4_output_names():
    assert out_name("pbf", None, 1, False) == "sched_pbf_seed1.csv"
    assert out_name("pbf", "r18", 1, False) == "sched_pbf_r18_seed1.csv"
    assert out_name("qssf", "r18", 7, False) == "sched_qssf_r18_seed7.csv"
    assert out_name("fifo", "r18", 2, False) == "sched_fifo_seed2.csv"
    assert out_name("befifo", "r18", 10, True) == "sched_befifo_seed10_dry.csv"


# ---------- R26 fair plan ----------
from fair import parse_seeds, parse_policies, fair_plan, POLICIES, ALL_POLICIES

def test_R26_parse_seeds():
    assert parse_seeds("1-4") == [1, 2, 3, 4]
    assert parse_seeds("5,6,7") == [5, 6, 7]
    assert parse_seeds(None) == list(range(1, 11))
    with pytest.raises(ValueError):
        parse_seeds("0-2")

def test_R26_option_A_default_policies():
    assert POLICIES == ["befifo", "qssf", "pbf"]
    assert ALL_POLICIES == ["fifo", "befifo", "sjf", "backfill", "qssf", "pbf"]
    assert parse_policies(None) == POLICIES
    assert parse_policies("pbf,fifo") == ["fifo", "pbf"]        # kept in the fixed list order
    with pytest.raises(ValueError):
        parse_policies("pbf,kueue")

def test_R26_plan_option_A_30_runs_rotated():
    plan = fair_plan(parse_seeds(None))
    assert len(plan) == 30
    assert [p for s, p in plan if s == 1] == ["befifo", "qssf", "pbf"]
    assert [p for s, p in plan if s == 2] == ["qssf", "pbf", "befifo"]
    assert [p for s, p in plan if s == 3] == ["pbf", "befifo", "qssf"]
    assert [p for s, p in plan if s == 4] == ["befifo", "qssf", "pbf"]       # (4 - 1) mod 3 = 0
    assert [s for s, _ in plan] == [s for s in range(1, 11) for _ in range(3)]   # seed by seed

def test_R26_plan_six_policies_rotated_per_seed():
    plan = fair_plan([1, 2, 7], ALL_POLICIES)
    assert len(plan) == 18
    assert [p for s, p in plan if s == 1] == ALL_POLICIES
    assert [p for s, p in plan if s == 2] == ["befifo", "sjf", "backfill", "qssf", "pbf", "fifo"]
    assert [p for s, p in plan if s == 7] == ALL_POLICIES      # (7 - 1) mod 6 = 0


# ---------- R27 analysis ----------
from analyse_fair import sign_test_p, verdict

def test_R27_sign_test_values():
    assert sign_test_p(9, 1) == pytest.approx(22 / 1024)      # 2 x (C(10,9) + C(10,10)) / 2^10
    assert sign_test_p(3, 0) == pytest.approx(0.25)
    assert sign_test_p(5, 5) == pytest.approx(1.0)

def test_R27_verdict_rule():
    assert verdict("pbf", "befifo", 9, 1, 0, 10) == "pbf wins"
    assert verdict("pbf", "befifo", 1, 9, 0, 10) == "befifo wins"
    assert verdict("pbf", "befifo", 8, 2, 0, 10) == "no significant difference"
    assert verdict("pbf", "befifo", 9, 0, 1, 10) == "pbf wins"        # lower on 9 of the 10 seeds (1 tie)
    assert verdict("pbf", "befifo", 8, 1, 1, 10) == "no significant difference"
    assert verdict("pbf", "befifo", 3, 0, 0, 3).startswith("rule not applied")
