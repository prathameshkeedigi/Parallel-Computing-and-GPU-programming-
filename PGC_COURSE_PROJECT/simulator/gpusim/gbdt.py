"""R27: QSSF-style runtime predictor (P12 Algorithm 1 without job names): pred = lam*P_R + (1-lam)*P_M.
P_R = rolling estimate from finished jobs (R18 rules; quantile q), P_M = GBDT (quantile loss q) on ln(duration)."""
import copy
import math
from bisect import insort
from collections import Counter, defaultdict
from statistics import median

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

NUM = ("cpu_num", "node_num", "hour", "weekday")
CAT = ("vc", "user")
MAX_CODES = 255          # HistGradientBoosting limit per categorical feature; rarer values -> missing


def _q(sorted_x, q):
    """Median for q = 0.5, else nearest-rank quantile sorted(x)[ceil(q*len) - 1] (R27.1)."""
    n = len(sorted_x)
    if q == 0.5:
        return sorted_x[n // 2] if n % 2 else (sorted_x[n // 2 - 1] + sorted_x[n // 2]) / 2
    return sorted_x[max(0, math.ceil(q * n) - 1)]


class _Rolling:          # R27.1: last 5 per (user, n) -> all per n -> all -> default 1.0
    def __init__(self, q):
        self.q, self.last, self.by_n, self.all = q, defaultdict(list), defaultdict(list), []

    def add(self, user, n, runtime):
        last = self.last[(user, n)]
        last.append(runtime)
        if len(last) > 5:
            del last[0]
        insort(self.by_n[n], runtime)
        insort(self.all, runtime)

    def est(self, user, n):
        if self.last.get((user, n)):
            x = self.last[(user, n)]
            return median(x) if self.q == 0.5 else _q(sorted(x), self.q)
        if self.by_n.get(n):
            return _q(self.by_n[n], self.q)
        if self.all:
            return _q(self.all, self.q)
        return 1.0


class QSSFPredictor:
    def __init__(self, train_rows, q=0.5, lam=0.5, seed=0):
        self.q, self.lam = q, lam
        rows = list(train_rows)
        idx = range(len(rows))
        by_end = sorted(idx, key=lambda i: (rows[i]["end_ts"], i))
        by_sub = sorted(idx, key=lambda i: (rows[i]["submit_ts"], i))
        # training feature ln(P_R): only rows that ended at or before this row's submit time (no future information)
        roll, k, pr = _Rolling(q), 0, [0.0] * len(rows)
        for i in by_sub:
            while k < len(by_end) and rows[by_end[k]]["end_ts"] <= rows[i]["submit_ts"]:
                r = rows[by_end[k]]; roll.add(r["user"], r["num_gpus"], r["duration"]); k += 1
            pr[i] = roll.est(rows[i]["user"], rows[i]["num_gpus"])
        # rolling history for prediction time: every training row, in end_ts order
        self.roll = _Rolling(q)
        for i in by_end:
            r = rows[i]; self.roll.add(r["user"], r["num_gpus"], r["duration"])
        # categorical codes fitted on the training rows (most frequent MAX_CODES values; others -> missing)
        self.codes = {c: {v: n for n, (v, _) in enumerate(Counter(r[c] for r in rows).most_common(MAX_CODES))}
                      for c in CAT}
        X = np.array([self._x(r["num_gpus"], r, r["user"], pr[i]) for i, r in enumerate(rows)], dtype=float)
        y = np.log([r["duration"] for r in rows])
        cat_mask = [False] * (1 + len(NUM)) + [True] * len(CAT) + [False]
        self.model = HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=seed,
                                                   categorical_features=cat_mask).fit(X, y)

    def _x(self, n, feat, user, p_r):
        feat = feat or {}
        num = [float(feat[c]) if feat.get(c) is not None else np.nan for c in NUM]
        cat = [self.codes[c].get(user if c == "user" else feat.get(c), np.nan) for c in CAT]
        return [float(n)] + num + cat + [math.log(p_r)]

    def predict(self, job):                                   # R27.3
        p_r = self.roll.est(job.user, job.num_gpus)
        if self.lam == 1:
            return p_r
        p_m = math.exp(float(self.model.predict(np.array([self._x(job.num_gpus, job.feat, job.user, p_r)]))[0]))
        return self.lam * p_r + (1 - self.lam) * p_m

    def add(self, job, runtime):                              # R26 / R27.1
        self.roll.add(job.user, job.num_gpus, runtime)

    def clone(self):                                          # R27.4: shared model, own rolling history
        c = copy.copy(self)
        c.roll = copy.deepcopy(self.roll)
        return c
