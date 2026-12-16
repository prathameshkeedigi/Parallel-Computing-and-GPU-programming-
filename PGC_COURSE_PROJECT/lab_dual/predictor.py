"""R18 (REQUIREMENTS_POLICY.md): runtime prediction from finished jobs only.
q = 0.5 is the R18 median (unchanged). q = 0.75 is the cautious variant (R22): the 75th percentile (nearest rank) of the same
jobs, so it guesses long more often and under-predicts less (the Helios E11 finding)."""
import math
from statistics import median


def quant(xs, q):
    """R22.1: q = 0.5 gives exactly statistics.median (R18); other q -> nearest-rank sorted(x)[ceil(q*n) - 1],
    the same rule as the Helios predictor (simulator R27.1)."""
    xs = sorted(xs)
    if q == 0.5:
        return median(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)]


def predict(user, ngpu, history, default, q=0.5):
    same = [r for u, n, r in history if u == user and n == ngpu]
    if same:
        return quant(same[-5:], q)
    by_n = [r for u, n, r in history if n == ngpu]
    if by_n:
        return quant(by_n, q)
    if history:
        return quant([r for _, _, r in history], q)
    return default
