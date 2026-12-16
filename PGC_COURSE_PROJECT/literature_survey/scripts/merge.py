"""Merge hit lists, deduplicate by normalised title, keep 2021-2026 (+ foundational check list)."""
import json, glob, re, sys, csv, os
API, OUT = sys.argv[1], sys.argv[2]
norm = lambda t: re.sub(r"[^a-z0-9]", "", (t or "").lower())
recs, raw = {}, 0
for f in sorted(glob.glob(f"{API}/*_S*.json")):
    db, sid = os.path.basename(f)[:-5].split("_")
    for r in json.load(open(f, encoding="utf-8")):
        raw += 1
        k = norm(r["title"])
        if not k: continue
        e = recs.setdefault(k, {"title": r["title"], "year": r["year"], "venues": set(), "dois": set(), "found_by": set(), "cites": 0})
        e["venues"].add(r.get("venue") or "?"); e["found_by"].add(f"{db}:{sid}")
        if r.get("doi"): e["dois"].add(r["doi"])
        if r.get("id"): e["dois"].add(r["id"])
        e["cites"] = max(e["cites"], r.get("cites") or 0)
        e["year"] = min(e["year"], r["year"]) if e["year"] else r["year"]
print("raw records:", raw, "unique after dedup:", len(recs))
rows = sorted(recs.values(), key=lambda e: -e["cites"])
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["title", "year", "venues", "ids", "found_by", "openalex_citations"])
    for e in rows:
        w.writerow([e["title"], e["year"], "; ".join(sorted(e["venues"])), "; ".join(sorted(e["dois"])), "; ".join(sorted(e["found_by"])), e["cites"]])
print("2021+:", sum(1 for e in rows if e["year"] >= 2021))
