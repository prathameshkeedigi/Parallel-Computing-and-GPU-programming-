"""Run survey searches S1-S6 on OpenAlex and arXiv; log counts and save hit lists."""
import csv, json, sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from datetime import date

OUT, LOG = sys.argv[1], sys.argv[2]
UA = {"User-Agent": "Mozilla/5.0 (course-literature-survey)"}

# Search strings from the method document (section 4.2), unchanged in meaning.
S = {
 "S1": '("GPU cluster" OR "GPU datacenter") AND (scheduling OR scheduler) AND ("deep learning" OR "DNN training" OR "AI workloads")',
 "S2": '("gang scheduling" OR "preemptive scheduling" OR backfilling) AND ("deep learning" OR GPU)',
 "S3": '(fairness OR "finish-time fairness" OR "heterogeneity-aware") AND ("GPU cluster" OR "deep learning jobs") AND scheduling',
 "S4": '("GPU sharing" OR "GPU packing" OR fragmentation OR "job placement") AND ("deep learning" OR cluster)',
 "S5": '("workload trace" OR "cluster trace" OR "workload characterization") AND (GPU OR "deep learning")',
 "S6": '("scheduler simulator" OR simulation OR simulator) AND ("GPU cluster" OR "deep learning scheduling")',
}

def arx(q):  # translate to arXiv syntax: every term searched in abstract (abs covers title words in practice)
    import re
    return re.sub(r'("[^"]+"|\b(?!AND\b|OR\b)[A-Za-z-]+\b)', r'abs:\1', q)

def get(url):
    err = None
    for i in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
        except Exception as e:
            err = e; time.sleep(5 * (i + 1))
    raise err

today = date.today().isoformat()
ARXPREV = {"S1": 35, "S2": 21, "S3": 11}
PREV = {"S1": 195, "S2": 160, "S3": 59}  # all-years counts printed by the first run (same day)
rows = []
for sid, q in S.items():
    # ---- OpenAlex, all years and 2021+ ----
    base = "https://api.openalex.org/works?"
    n_all = PREV.get(sid) or json.loads(get(base + urllib.parse.urlencode({"filter": f"title_and_abstract.search:{q}", "per_page": 1})))["meta"]["count"]
    import os
    if os.path.exists(f"{OUT}/openalex_{sid}.json"):
        items = json.load(open(f"{OUT}/openalex_{sid}.json", encoding="utf-8")); cursor = None
    else:
        items, cursor = [], "*"
    while cursor:
        url = base + urllib.parse.urlencode({
            "filter": f"title_and_abstract.search:{q},publication_year:2018-2026",
            "per_page": 200, "sort": "relevance_score:desc",
            "select": "id,doi,title,publication_year,type,cited_by_count,primary_location"})
        d = json.loads(get(url))
        for r in d["results"]:
            src = ((r.get("primary_location") or {}).get("source") or {})
            items.append({"title": r["title"], "year": r["publication_year"], "venue": src.get("display_name"),
                          "doi": r["doi"], "type": r["type"], "cites": r["cited_by_count"], "oa_id": r["id"]})
        cursor = None  # one page only (top 200 by relevance) to stay within the free budget
        if len(items) >= 2000: break
        time.sleep(0.5)
    json.dump(items, open(f"{OUT}/openalex_{sid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    n21 = sum(1 for x in items if x["year"] and x["year"] >= 2021)
    rows.append(["OpenAlex (title+abstract)", sid, q, today, n_all, n21])
    print(sid, "openalex all:", n_all, "2021+:", n21, flush=True)

    # ---- arXiv ----
    aq = arx(q)
    if os.path.exists(f"{OUT}/arxiv_{sid}.json"):
        ai = json.load(open(f"{OUT}/arxiv_{sid}.json", encoding="utf-8"))
        rows.append(["arXiv (abstract)", sid, aq, today, ARXPREV[sid], sum(1 for x in ai if x["year"] >= 2021)]); continue
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": aq, "max_results": 500})
    ns = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
    root = ET.fromstring(get(url))
    total = root.find("o:totalResults", ns).text
    ai = [{"title": " ".join(e.find("a:title", ns).text.split()), "year": int(e.find("a:published", ns).text[:4]),
           "venue": "arXiv", "id": e.find("a:id", ns).text} for e in root.findall("a:entry", ns)]
    json.dump(ai, open(f"{OUT}/arxiv_{sid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    rows.append(["arXiv (abstract)", sid, aq, today, total, sum(1 for x in ai if x["year"] >= 2021)])
    print(sid, "arxiv all:", total, flush=True)
    time.sleep(4)

with open(LOG, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["database", "search_id", "exact_query", "date", "results_all_years", "results_2021_2026"])
    w.writerows(rows)
