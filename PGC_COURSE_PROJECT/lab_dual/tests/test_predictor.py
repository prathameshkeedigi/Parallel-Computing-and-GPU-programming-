"""R18 (REQUIREMENTS_POLICY.md). Expected values computed by hand."""
from predictor import predict

H = [("u1", 1, 10), ("u2", 1, 30), ("u1", 2, 99)]

def test_R18_1_user_same_ngpu_median():
    assert predict("u1", 1, [("u1", 1, 10), ("u1", 1, 20), ("u1", 1, 30)], 5) == 20      # median(10,20,30)

def test_R18_1_last_five_only():
    h = [("u1", 1, v) for v in (1, 2, 3, 4, 100, 200)]
    assert predict("u1", 1, h, 5) == 4                                                    # median(2,3,4,100,200)

def test_R18_1_even_count_median():
    assert predict("u1", 1, [("u1", 1, 10), ("u1", 1, 20)], 5) == 15                     # (10+20)/2

def test_R18_1_other_ngpu_of_same_user_ignored():
    assert predict("u1", 2, H, 5) == 99

def test_R18_2_new_user_uses_same_ngpu():
    assert predict("u3", 1, H, 5) == 20                                                   # median(10,30)

def test_R18_3_no_same_ngpu_uses_all():
    assert predict("u3", 4, H, 5) == 30                                                   # median(10,30,99)

def test_R18_4_empty_history_default():
    assert predict("u1", 1, [], 7.5) == 7.5


def test_q50_is_exactly_the_r18_median():
    from predictor import predict
    h = [("u1", 1, x) for x in (9.0, 1.0, 5.0, 3.0, 7.0, 2.0)]
    assert predict("u1", 1, h, 4.0) == predict("u1", 1, h, 4.0, 0.5) == 3.0   # last 5 = 1,5,3,7,2 -> median 3


def test_q75_is_upper_quartile_of_last5_and_not_below_median():
    from predictor import predict
    h = [("u1", 1, x) for x in (100.0, 1.0, 2.0, 3.0, 4.0, 5.0)]   # last 5 = 1..5
    assert predict("u1", 1, h, 0.0) == 3.0
    assert predict("u1", 1, h, 0.0, 0.75) == 4.0
    assert predict("u2", 2, [], 7.0, 0.75) == 7.0                    # no history -> default


# ---- R22.1 nearest-rank quantile (written 2026-12-16 before the fix; expected values by hand) ----
# Each case is chosen so that linear interpolation would give a different answer (shown after "lin").

def test_R22_1_q75_four_values_nearest_rank():
    h = [("u1", 1, x) for x in (4.0, 1.0, 3.0, 2.0)]                 # sorted 1,2,3,4; ceil(0.75*4)=3 -> 3 (lin 3.25)
    assert predict("u1", 1, h, 0.0, 0.75) == 3.0

def test_R22_1_q75_two_values_takes_the_larger():
    h = [("u1", 1, 10.0), ("u1", 1, 20.0)]                           # ceil(0.75*2)=2 -> 20 (lin 17.5)
    assert predict("u1", 1, h, 0.0, 0.75) == 20.0

def test_R22_1_result_is_always_one_of_the_values():
    h = [("u1", 1, x) for x in (1.0, 2.0, 4.0, 8.0)]
    for q in (0.6, 0.75, 0.9):
        assert predict("u1", 1, h, 0.0, q) in (1.0, 2.0, 4.0, 8.0)

def test_R22_1_same_ngpu_level_uses_nearest_rank():
    h = [("u1", 1, 10.0), ("u2", 1, 20.0), ("u3", 1, 30.0), ("u4", 1, 40.0)]   # new user u9 -> all 1-GPU jobs
    assert predict("u9", 1, h, 0.0, 0.75) == 30.0                    # ceil(3)=3 -> 30 (lin 32.5)

def test_R22_1_all_jobs_level_uses_nearest_rank():
    h = [("u1", 1, 10.0), ("u2", 2, 20.0), ("u3", 1, 30.0), ("u4", 2, 40.0)]   # no 4-GPU job -> all jobs
    assert predict("u9", 4, h, 0.0, 0.75) == 30.0

def test_R22_1_seven_values_hand_worked():
    # PGC-S1-F1: expected values by hand, not by the formula. sorted 1,2,3,5,7,8,9 (n = 7)
    xs = [5.0, 1.0, 9.0, 3.0, 7.0, 2.0, 8.0]                          # same-ngpu level, all values used
    h = [(f"v{i}", 1, x) for i, x in enumerate(xs)]
    assert predict("new", 1, h, 0.0, 0.6) == 7.0                      # ceil(4.2)=5 -> 5th = 7 (lin 6.2)
    assert predict("new", 1, h, 0.0, 0.75) == 8.0                     # ceil(5.25)=6 -> 6th = 8 (lin 7.5)
    assert predict("new", 1, h, 0.0, 0.9) == 9.0                      # ceil(6.3)=7 -> 7th = 9 (lin 8.4)

def test_R22_1_single_value_history():
    # PGC-S1-F1 / B4.2: n = 1 -> the only value, for any valid q
    h = [("u1", 1, 12.0)]
    assert predict("u1", 1, h, 0.0, 0.1) == 12.0
    assert predict("u1", 1, h, 0.0, 0.75) == 12.0
