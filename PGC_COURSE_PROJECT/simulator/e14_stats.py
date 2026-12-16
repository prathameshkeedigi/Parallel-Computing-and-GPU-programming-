"""E14 decision rule (REQUIREMENTS.md v7, E14.3). Reads e14_jobs.csv.gz, writes e14_stats.csv and prints.
Difference = A's JCT - B's JCT per job (paired: same job in the same month); negative = A faster.
"A better" only if A wins >= 3 of 4 test months AND the 95 % paired-bootstrap interval over all test jobs is below 0."""
import csv, gzip, os
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MONTHS = ("jun", "jul", "aug", "sep")
QUESTIONS = [("pbf", "befifo"), ("qssf_be", "befifo")]          # fixed before the run; (A, B)
REPS, SEED = 2000, 0


def boot_ci(diffs, reps=REPS, seed=SEED):
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def decide(months_won_a, months_won_b, lo, hi):
    if months_won_a >= 3 and hi < 0:
        return "A better"
    if months_won_b >= 3 and lo > 0:
        return "B better"
    return "no clear difference"


def load():
    data = defaultdict(dict)                     # (month, policy) -> {job_id: (vc, jct)}
    with gzip.open(os.path.join(HERE, "e14_jobs.csv.gz"), "rt", newline="") as f:
        for r in csv.DictReader(f):
            data[(r["test_month"], r["policy"])][r["job_id"]] = (r["vc"], float(r["jct_s"]))
    return data


if __name__ == "__main__":
    data = load()
    rows = []
    for a, b in QUESTIONS:
        alld, wa, wb, vca, vcb = [], 0, 0, 0, 0
        for m in MONTHS:
            A, B = data[(m, a)], data[(m, b)]
            assert A.keys() == B.keys(), m                       # paired: identical jobs
            ids = sorted(A)
            d = [A[k][1] - B[k][1] for k in ids]
            alld += d
            lo, hi = boot_ci(d)
            ma, mb = np.mean([A[k][1] for k in ids]), np.mean([B[k][1] for k in ids])
            wa += ma < mb; wb += mb < ma
            per_vc = defaultdict(lambda: [[], []])
            for k in ids:
                per_vc[A[k][0]][0].append(A[k][1]); per_vc[A[k][0]][1].append(B[k][1])
            va = sum(np.mean(x) < np.mean(y) for x, y in per_vc.values())
            vb = sum(np.mean(y) < np.mean(x) for x, y in per_vc.values())
            vca += va; vcb += vb
            rows.append({"A": a, "B": b, "scope": m, "jobs": len(ids), "avg_jct_A_s": round(ma), "avg_jct_B_s": round(mb),
                         "mean_diff_s": round(float(np.mean(d))), "ci95_lo_s": round(lo), "ci95_hi_s": round(hi),
                         "vc_wins_A": va, "vc_wins_B": vb, "vc_count": len(per_vc), "decision": ""})
        lo, hi = boot_ci(alld)
        dec = decide(wa, wb, lo, hi)
        rows.append({"A": a, "B": b, "scope": "all 4 months", "jobs": len(alld), "avg_jct_A_s": "", "avg_jct_B_s": "",
                     "mean_diff_s": round(float(np.mean(alld))), "ci95_lo_s": round(lo), "ci95_hi_s": round(hi),
                     "vc_wins_A": vca, "vc_wins_B": vcb, "vc_count": "", "decision": f"{dec} (months won A {wa}, B {wb})"})
    with open(os.path.join(HERE, "e14_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)
