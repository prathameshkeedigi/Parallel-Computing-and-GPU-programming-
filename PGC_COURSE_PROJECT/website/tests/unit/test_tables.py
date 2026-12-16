"""W2.5, W2.6, W4.1, W4.6, WG7, WG8: display tables are built in core (no numbers typed in pages)."""
from core import facts, figures as G, tables as T
from golden.test_example import G1

POL_NAMES = {"FIFO": "fifo", "SJF": "sjf", "EASY backfill": "backfill", "QSSF": "qssf", "PBF (ours)": "pbf",
             "Kueue-style BestEffortFIFO": "befifo"}


def test_W2_5_summary_equals_golden_values():
    s = T.example_summary()
    assert s.attrs["label"] == "simulated"
    assert {POL_NAMES[p]: v for p, v in zip(s["Policy"], s["Avg JCT (s)"])} == {p: G1[p][1] for p in G1}


def test_WG8_upper_bound_rows_are_a_separate_table():
    ub = T.example_upper_bound()
    assert ub.attrs["label"] == "upper_bound" and list(ub["Policy"]) == ["SJF", "EASY backfill"]
    assert list(ub["Avg JCT (s)"]) == [4.40, 5.00]


def test_W2_6_no_identical_schedules():
    assert T.identical_pairs(True) == [] and T.identical_pairs(False) == []


def test_W2_6_example_table():
    e = T.example_table()
    assert list(e["Job"]) == list("ABCDE") and list(e["Predicted runtime (s)"]) == [4, 1, 3, 3, 2]


def test_W4_1_preregistered_verdicts():
    v = T.fair_verdicts()
    assert list(v["Verdict"]) == ["pbf wins", "no significant difference"]
    assert list(v["Seeds PBF lower"]) == [10, 5] and list(v["Sign test p"]) == [0.002, 1.0]


def test_WG7_fair_and_first_tables_never_mix():
    fm, fr = T.fair_means(), T.first_means()
    assert fm.attrs["source"] == "fair" and fr.attrs["source"] == "first"
    assert list(fm["Avg JCT (s)"]) == [facts.get("FAIR_MEANS").value[p]["avg_jct_s"] for p in ("befifo", "qssf", "pbf")]
    assert list(fr["Avg JCT (s)"]) == [facts.get("FIRST_RUN_MEANS").value[p]["avg_jct_s"]
                                       for p in ("fifo", "sjf", "backfill", "pbf")]
    assert T.fair_per_seed().attrs["source"] == "fair"
    assert set(G.means_bar(fm).data[0].x) == set(fm["Policy"])           # the chart uses the fair table only


def test_WG8_W4_6_first_run_rows_name_the_exact_runtime_and_are_not_ranked():
    fr = T.first_means()
    assert list(fr["Policy"]) == ["FIFO", "SJF", "EASY backfill", "PBF (ours)"]          # fixed order, no ranking
    seen = dict(zip(fr["Policy"], fr["Runtime seen"]))
    assert "upper bound" in seen["SJF"] and "upper bound" in seen["EASY backfill"]
    assert "Rank" not in fr.columns and fr.attrs["label"] == "not_fair"


def test_D15_means_bar_one_series_policy_colours_labels():
    fig = G.means_bar(T.fair_means())
    assert len(fig.data) == 1 and not fig.layout.showlegend and fig.data[0].text is not None
