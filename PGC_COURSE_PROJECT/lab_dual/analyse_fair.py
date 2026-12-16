"""Fair-rerun analysis (REQUIREMENTS_POLICY.md R27; rule fixed before any fair run).
Usage: python analyse_fair.py [folder ...]   (default: every results_fair* folder next to this file, e.g. the
unzipped folders from the three lab machines). Add --dry to read the *_dry.csv test files.
Outputs (in results_fair/): fair_summary.csv (per seed and policy), fair_pairs.csv (per pair of policies)."""
import csv, glob, math, os, re, sys, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ALL = ["fifo", "befifo", "sjf", "backfill", "qssf", "pbf"]
QUESTIONS = [("pbf", "befifo"), ("pbf", "qssf")]                 # R27.2
TIE = 0.01                                                       # R27.3: |difference| < 0.01 s counts as a tie


def sign_test_p(wins, losses):
    """Two-sided sign test, ties already removed."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = max(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def verdict(a, b, wa, wb, ties, nseeds):
    if nseeds < 10:
        return f"rule not applied ({nseeds} seeds < 10); sign-test p = {sign_test_p(wa, wb):.3f}"
    if wa >= 9:
        return f"{a} wins"
    if wb >= 9:
        return f"{b} wins"
    return "no significant difference"


def metrics(path):
    rows = list(csv.DictReader(open(path)))
    jct = [float(r["jct_s"]) for r in rows]
    wait2 = [float(r["wait_s"]) for r in rows if r["ngpu"] == "2"]
    return {"jobs": len(rows), "avg_jct_s": round(st.mean(jct), 3),
            "avg_wait_2gpu_s": round(st.mean(wait2), 3) if wait2 else "",
            "max_wait_s": round(max(float(r["wait_s"]) for r in rows), 3),
            "makespan_s": round(max(float(r["end_s"]) for r in rows), 3)}


def main(argv):
    dry = "--dry" in argv
    dirs = [d for d in argv if d != "--dry"] or sorted(glob.glob(os.path.join(HERE, "results_fair*")))
    dirs = [d for d in dirs if os.path.isdir(d)]
    pat = re.compile(r"sched_([a-z]+?)(?:_r18)?_seed(\d+)" + ("_dry" if dry else "") + r"\.csv$")
    data = {}
    for d in dirs:
        for f in sorted(os.listdir(d)):
            m = pat.match(f)
            if not m or m.group(1) not in ALL:
                continue
            key = (int(m.group(2)), m.group(1))
            if key in data:
                sys.exit(f"STOP: seed {key[0]} {key[1]} found twice ({f} in {d}). Keep one copy.")
            data[key] = dict(metrics(os.path.join(d, f)), folder=os.path.basename(d))
    global POLICIES
    POLICIES = [p for p in ALL if any(q == p for _, q in data)]       # R27.5: policies found in the data
    seeds = sorted({s for s, p in data if all((s, q) in data for q in POLICIES)})
    missing = sorted({s for s, _ in data} - set(seeds))
    if missing:
        print("seeds with missing policies (left out):", missing)
    if not seeds:
        sys.exit("No complete seed found.")
    out = os.path.join(HERE, "results_fair"); os.makedirs(out, exist_ok=True)
    summary = [dict(seed=s, policy=p, **data[(s, p)]) for s in seeds for p in POLICIES]
    with open(os.path.join(out, "fair_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    print(f"\nSeeds used: {seeds} ({len(seeds)})\n\nMean over seeds:")
    for p in POLICIES:
        v = [data[(s, p)] for s in seeds]
        w2 = [x["avg_wait_2gpu_s"] for x in v if x["avg_wait_2gpu_s"] != ""]
        print(f"  {p:9s} avg JCT {st.mean(x['avg_jct_s'] for x in v):7.2f} s | 2-GPU wait "
              f"{(st.mean(w2) if w2 else float('nan')):7.2f} s | max wait {st.mean(x['max_wait_s'] for x in v):7.2f} s"
              f" | makespan {st.mean(x['makespan_s'] for x in v):7.2f} s")
    pairs = []
    for i, a in enumerate(POLICIES):
        for b in POLICIES[i + 1:]:
            diffs = [data[(s, a)]["avg_jct_s"] - data[(s, b)]["avg_jct_s"] for s in seeds]
            wa = sum(d <= -TIE for d in diffs); wb = sum(d >= TIE for d in diffs); ties = len(diffs) - wa - wb
            q = (a, b) in QUESTIONS or (b, a) in QUESTIONS
            pairs.append({"a": a, "b": b, "seeds": len(seeds), "a_lower": wa, "b_lower": wb, "ties": ties,
                          "mean_diff_a_minus_b_s": round(st.mean(diffs), 3), "sign_test_p": round(sign_test_p(wa, wb), 4),
                          "question": "yes" if q else "",
                          "verdict": verdict(a, b, wa, wb, ties, len(seeds)) if q else ""})
    with open(os.path.join(out, "fair_pairs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairs[0].keys())); w.writeheader(); w.writerows(pairs)
    print("\nPre-registered questions (R27):")
    for r in pairs:
        if r["question"]:
            print(f"  {r['a']} vs {r['b']}: {r['a']} lower on {r['a_lower']}, {r['b']} lower on {r['b_lower']}, "
                  f"ties {r['ties']}; mean diff {r['mean_diff_a_minus_b_s']:+.2f} s; p = {r['sign_test_p']} -> {r['verdict']}")
    print(f"\nwrote {out}/fair_summary.csv and fair_pairs.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
