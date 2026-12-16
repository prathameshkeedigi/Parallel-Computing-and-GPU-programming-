"""Tests for e14_stats.py (REQUIREMENTS.md v7, E14.3 decision rule). Written together with the code (not run red first)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e14_stats import decide, boot_ci


def test_decide_needs_3_of_4_months_and_interval_without_zero():
    assert decide(months_won_a=3, months_won_b=1, lo=-500.0, hi=-100.0) == "A better"
    assert decide(months_won_a=1, months_won_b=3, lo=100.0, hi=600.0) == "B better"
    assert decide(months_won_a=2, months_won_b=2, lo=-500.0, hi=-100.0) == "no clear difference"   # months split
    assert decide(months_won_a=4, months_won_b=0, lo=-500.0, hi=50.0) == "no clear difference"     # interval has 0
    assert decide(months_won_a=3, months_won_b=1, lo=100.0, hi=600.0) == "no clear difference"     # signs disagree


def test_boot_ci_constant_differences_and_seed():
    lo, hi = boot_ci([5.0] * 50, reps=200, seed=0)
    assert lo == 5.0 and hi == 5.0
    assert boot_ci([1.0, 2.0, 9.0, -3.0], reps=500, seed=0) == boot_ci([1.0, 2.0, 9.0, -3.0], reps=500, seed=0)
