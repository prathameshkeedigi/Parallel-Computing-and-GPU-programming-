"""Fair-rerun plan (REQUIREMENTS_POLICY.md R26; Option A: befifo, qssf, pbf x 10 seeds by default)."""
ALL_POLICIES = ["fifo", "befifo", "sjf", "backfill", "qssf", "pbf"]
POLICIES = ["befifo", "qssf", "pbf"]                     # Option A default (user decision 2026-12-16)


def parse_seeds(text):
    """'1-4' -> [1, 2, 3, 4]; '5,6,7' -> [5, 6, 7]; None -> 1..10. Seeds must be 1..10."""
    if text is None:
        return list(range(1, 11))
    if "-" in text:
        lo, hi = (int(x) for x in text.split("-"))
        seeds = list(range(lo, hi + 1))
    else:
        seeds = [int(x) for x in text.split(",")]
    if not seeds or any(s < 1 or s > 10 for s in seeds):
        raise ValueError("seeds must be between 1 and 10, e.g. 1-4 or 5,6,7")
    return seeds


def parse_policies(text):
    """None -> Option A default; 'pbf,fifo' -> in the fixed ALL_POLICIES order."""
    if text is None:
        return list(POLICIES)
    asked = [x.strip() for x in text.split(",") if x.strip()]
    bad = [x for x in asked if x not in ALL_POLICIES]
    if bad or not asked:
        raise ValueError(f"unknown policy {bad}; choose from {ALL_POLICIES}")
    return [p for p in ALL_POLICIES if p in asked]


def fair_plan(seeds, policies=None):
    """Seed by seed; inside a seed the policy list is rotated by (seed - 1) mod len(policies)."""
    pols = list(policies or POLICIES)
    plan = []
    for s in seeds:
        k = (s - 1) % len(pols)
        plan += [(s, p) for p in pols[k:] + pols[:k]]
    return plan
