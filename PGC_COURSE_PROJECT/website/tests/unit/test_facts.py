"""WG1, WG2: every fact is computed from its CSV and equals the README value (independent oracle,
README sections 6.2-6.4 and 6.3 E14, recomputed by hand-checked scripts on 2026-12-17)."""
import pytest
from core import facts, loaders


def test_WG1_loader_checks_columns():
    with pytest.raises(KeyError):
        loaders.read("lab_dual/results_fair/fair_pairs.csv", ["no_such_column"])


def test_WG1_sched_loader_reads_measured_rows():
    rows = loaders.sched("fair", "pbf", 1)
    assert len(rows) == 30 and {"start_s", "end_s", "gpus", "pred_s"} <= set(rows.columns)


def test_WG2_fair_pairs():
    f = facts.get("FAIR_PBF_VS_BE").value
    assert (f["pbf_lower"], f["other_lower"], f["ties"], f["p"], f["preregistered"]) == (10, 0, 0, 0.002, True)
    f = facts.get("FAIR_PBF_VS_QSSF").value
    assert (f["pbf_lower"], f["other_lower"], f["p"], f["verdict"]) == (5, 5, 1.0, "no significant difference")
    f = facts.get("FAIR_QSSF_VS_BE").value
    assert (f["qssf_lower"], f["other_lower"], f["p"], f["preregistered"]) == (9, 1, 0.0215, False)


def test_WG2_fair_means():
    m = facts.get("FAIR_MEANS").value
    assert m["befifo"] == {"avg_jct_s": 42.46, "avg_wait_2gpu_s": 73.33, "max_wait_s": 96.58, "makespan_s": 179.49}
    assert m["qssf"] == {"avg_jct_s": 37.58, "avg_wait_2gpu_s": 56.12, "max_wait_s": 130.78, "makespan_s": 186.93}
    assert m["pbf"] == {"avg_jct_s": 36.36, "avg_wait_2gpu_s": 53.78, "max_wait_s": 129.45, "makespan_s": 185.64}


def test_WG2_W4_4_prediction_accuracy():
    assert facts.get("LAB_PRED_ACC").value == {"within_2x_pct": 79.7, "under_half_pct": 17.0, "n": 300}


def test_WG2_W4_5_machine_slowdown():
    v = facts.get("LAB_SLOWDOWN").value
    assert v["fair"] == (1.32, 1.48) and v["first"] == (1.10, 1.14)


def test_WG2_W4_6_first_run_means():
    m = facts.get("FIRST_RUN_MEANS").value
    assert {p: m[p]["avg_jct_s"] for p in m} == {"fifo": 37.40, "sjf": 25.48, "backfill": 33.40, "pbf": 26.17}
    assert {p: m[p]["avg_wait_2gpu_s"] for p in m} == {"fifo": 34.61, "sjf": 31.31, "backfill": 32.55, "pbf": 40.90}


def test_WG2_W1_3_helios_e14():
    assert facts.get("HELIOS_E14_BE_WINS").value == {"wins": 4, "months": 4}
    assert facts.get("HELIOS_E14_DIFF").value == {"diff_s": 1506, "lo_s": 1125, "hi_s": 1898,
                                                  "vc_pbf": 18, "vc_be": 30}


def test_WG5_every_fact_has_label_and_source():
    from design.tokens import LABELS
    for fid in facts.IDS:
        f = facts.get(fid)
        assert f.label in LABELS and f.source and f.text, fid


def test_WG2_W4_2_not_preregistered_extra_results():
    assert facts.get("FAIR_EXTRA").value == {"be_lower_makespan": 10, "be_lower_max_wait": 9, "seeds": 10}


def test_WG2_W4_1_fair_setup_from_run_log():
    assert facts.get("FAIR_SETUP").value == {"runs": 30, "minutes": 92.1}
