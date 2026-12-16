"""Verify bibliographic records: Crossref for DOIs, USENIX page for USENIX papers, arXiv abs page for preprint copy."""
import json, re, sys, time, urllib.request
OUT = sys.argv[1]
UA = {"User-Agent": "Mozilla/5.0 (course-literature-survey)"}
DOI = {"P03": "10.1145/3458817.3480859", "P04": "10.1109/tnsm.2021.3139607", "P05": "10.1145/3581784.3607042",
       "P07": "10.1145/3652892.3654792", "P08": "10.1145/3772052.3772257", "P11": "10.1007/s11432-024-4227-2",
       "P12": "10.1145/3458817.3476223", "P14": "10.1145/3627703.3629583", "S01": "10.1145/3638757"}
USENIX = {"P01": "osdi21/presentation/qiao", "P02": "nsdi21/presentation/hwang", "P06": "nsdi23/presentation/zheng",
          "P09": "osdi22/presentation/mohan", "P10": "atc23/presentation/weng", "P13": "nsdi22/presentation/weng",
          "F01": "osdi18/presentation/xiao", "F02": "nsdi19/presentation/gu", "F03": "atc19/presentation/jeon",
          "F04": "nsdi20/presentation/mahajan", "F05": "osdi20/presentation/narayanan-deepak"}
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
res = {}
for pid, d in DOI.items():
    try:
        m = json.loads(get("https://api.crossref.org/works/" + d))["message"]
        a = m.get("author", [])
        res[pid] = {"doi": "https://doi.org/" + d, "title": m["title"][0], "venue": (m.get("container-title") or [""])[0],
                    "year": (m.get("published-print") or m.get("published-online") or m.get("issued"))["date-parts"][0][0],
                    "authors": ", ".join(f"{x.get('given','')} {x.get('family','')}".strip() for x in a),
                    "pages": m.get("page", ""), "volume": m.get("volume", ""), "checked": "Crossref"}
    except Exception as e:
        res[pid] = {"doi": d, "error": str(e)}
    print(pid, res[pid].get("year"), "|", res[pid].get("title", res[pid].get("error"))[:70], "|", res[pid].get("venue", "")[:55], flush=True)
    time.sleep(1)
for pid, path in USENIX.items():
    try:
        h = get("https://www.usenix.org/conference/" + path).decode("utf-8", "ignore")
        t = re.sub(r"<[^>]+>", "", re.search(r'<h1 id="page-title">(.*?)</h1>', h, re.S).group(1)).strip()
        auth = re.search(r'field-name-field-paper-people-text.*?<p>(.*?)</p>', h, re.S)
        auth = re.sub(r"<[^>]+>", "", auth.group(1)).strip() if auth else ""
        res[pid] = {"url": "https://www.usenix.org/conference/" + path, "title": t, "authors": auth,
                    "venue": path.split("/")[0], "checked": "USENIX page"}
    except Exception as e:
        res[pid] = {"url": path, "error": str(e)}
    print(pid, res[pid].get("venue"), "|", res[pid].get("title", res[pid].get("error"))[:70], "|", res[pid].get("authors", "")[:90], flush=True)
    time.sleep(2)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
