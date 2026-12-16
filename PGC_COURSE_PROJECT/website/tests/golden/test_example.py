"""G1 (W2.2, W2.6): the example job set gives the hand-checked schedules of DESIGN_WEB section 5."""
import pytest
from core import sim_runner as S
from core.paths import Job, simulate

POLS = ("fifo", "sjf", "backfill", "qssf", "pbf", "befifo")
# start-end per job, avg JCT, makespan (DESIGN_WEB section 5, worked out by hand)
G1 = {"fifo":     ({"A": (0, 4), "B": (4, 5), "C": (5, 11), "D": (5, 8), "E": (5, 7)}, 6.60, 11),
      "sjf":      ({"A": (4, 8), "B": (0, 1), "C": (1, 7), "D": (1, 4), "E": (2, 4)}, 4.40, 8),
      "backfill": ({"A": (0, 4), "B": (6, 7), "C": (0, 6), "D": (7, 10), "E": (7, 9)}, 6.80, 10),
      "qssf":     ({"A": (5, 9), "B": (4, 5), "C": (5, 11), "D": (0, 3), "E": (2, 4)}, 6.00, 11),
      "pbf":      ({"A": (7, 11), "B": (6, 7), "C": (0, 6), "D": (0, 3), "E": (2, 4)}, 5.80, 11),
      "befifo":   ({"A": (0, 4), "B": (7, 8), "C": (0, 6), "D": (4, 7), "E": (4, 6)}, 5.80, 8)}


def times(res):
    return {j: (r.start, r.end) for j, r in res.jobs.items()}


def test_W2_6_example_set_matches_design_table():
    jobs = {j.id: (j.arrival, j.num_gpus, j.duration) for j in S.example_jobs()}
    assert jobs == {"A": (0, 2, 4), "B": (0, 4, 1), "C": (0, 2, 6), "D": (0, 1, 3), "E": (2, 1, 2)}
    pred = {j: r.pred for j, r in S.run_example("pbf").jobs.items()}
    assert pred == {"A": 4, "B": 1, "C": 3, "D": 3, "E": 2}          # C is the one wrong prediction


@pytest.mark.parametrize("pol", POLS)
def test_W2_2_G1_schedule_is_the_hand_checked_one(pol):
    res = S.run_example(pol)
    exp, jct, mk = G1[pol]
    assert times(res) == exp
    assert round(res.metrics["avg_jct"], 2) == jct and res.metrics["makespan"] == mk


@pytest.mark.parametrize("pol", POLS)
def test_W2_2_G1_runner_equals_direct_gpusim_call(pol):
    direct = simulate([Job(*a) for a in [("A", 0, 2, 4, None, "user_A"), ("B", 0, 4, 1, None, "user_B"),
                                         ("C", 0, 2, 6, None, "user_C"), ("D", 0, 1, 3, None, "user_D"),
                                         ("E", 2, 1, 2, None, "user_E")]],
                      servers=1, gpus_per_server=4, policy=pol, startup_s=0, pred_default=5.0, online=True,
                      history=[("user_A", 2, 4), ("user_B", 4, 1), ("user_C", 2, 3), ("user_D", 1, 3),
                               ("user_E", 1, 2)])
    assert times(S.run_example(pol)) == times(direct) and S.run_example(pol).metrics == direct.metrics


def test_W2_6_all_six_schedules_differ():
    s = [tuple(sorted(times(S.run_example(p)).items())) for p in POLS]
    assert len(set(s)) == 6


def test_W2_2_upper_bound_switch():
    """True runtimes (online=False): SJF 4.40, backfill 5.00; the four others unchanged."""
    ub = {p: S.run_example(p, online=False) for p in POLS}
    assert round(ub["sjf"].metrics["avg_jct"], 2) == 4.40 and round(ub["backfill"].metrics["avg_jct"], 2) == 5.00
    for p in ("fifo", "qssf", "pbf", "befifo"):
        assert times(ub[p]) == G1[p][0]
