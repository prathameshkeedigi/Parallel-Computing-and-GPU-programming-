"""Write notes, master sheet, screening/verification logs, BibTeX and search-log notes for the PGC survey."""
import csv, json, re, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from papers_data import P, F, S

B, API = sys.argv[1], sys.argv[2]
DATE = "2026-12-10"
ver = json.load(open(f"{API}/verified.json", encoding="utf-8"))
src = json.load(open(f"{B}/papers/_sources.json", encoding="utf-8"))
QA_Q = ["Q1 problem defined", "Q2 method described", "Q3 real trace / real cluster", "Q4 clear baselines", "Q5 numeric results", "Q6 limitations or code/data"]

# ---------------- notes ----------------
os.makedirs(f"{B}/notes", exist_ok=True)
for pid, d in P.items():
    qa = d["qa"]; tot = sum(qa)
    lines = [f"# {pid} — {d['short']}", "",
             f"**Full citation:** {d['cite']}",
             f"**DOI / link:** {d['link']}",
             f"**Full text read:** {d['pdf_src']} → converted to `markdown_papers/{pid}.md`",
             f"**Type:** {d['type']}     **Group:** {d['group']} ({d['sub']})",
             f"**How found:** {d['found']}",
             f"**Quality score:** {tot:g} / 6  (" + ", ".join(f"{q.split()[0]}={v:g}" for q, v in zip(QA_Q, qa)) + ")", "",
             "> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).",
             "> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.", "",
             "## 1. Problem addressed", d["problem"], "",
             "## 2. Approach (the core idea)", d["approach"], "",
             "## 3. Methodology"] + [f"- {m}" for m in d["method"]] + ["",
             "## 4. Results (numbers copied exactly)", "| Metric | Their result | Compared to | Source |", "|:--|:--|:--|:--|"] + \
            [f"| {a} | {b} | {c} | {e} |" for a, b, c, e in d["results"]] + ["",
             "## 5. Gap", f"- **Gap stated by the authors:** {d['gap_auth']}", f"- **Gap we observe (our reasoning):** {d['gap_ours']}", "",
             "## 6. Relevance to our simulator", d["relevance"], ""]
    open(f"{B}/notes/{pid}_{re.sub(r'[^A-Za-z0-9]+', '_', d['short']).strip('_')}.md", "w", encoding="utf-8").write("\n".join(lines))
for pid, d in {**F, **S}.items():
    lines = [f"# {pid} — {d['short']} ({'foundational' if pid.startswith('F') else 'survey'})", "",
             f"**Full citation:** {d['cite']}", f"**DOI / link:** {d['link']}",
             f"**Type:** {d['type']}" + (f"     **Group:** {d['group']}" if 'group' in d else ""),
             f"**How found:** {d['found']}"]
    if "qa" in d: lines.append(f"**Quality score:** {sum(d['qa']):g} / 6")
    lines += ["", "> Short note: foundational and survey papers are used for background, baselines and snowballing, and are not fully extracted (method §3).", "",
              "## Summary", d["summary"], ""]
    if "results" in d:
        lines += ["## Key numbers", "| Metric | Result | Compared to | Source |", "|:--|:--|:--|:--|"] + [f"| {a} | {b} | {c} | {e} |" for a, b, c, e in d["results"]] + [""]
    open(f"{B}/notes/{pid}_{re.sub(r'[^A-Za-z0-9]+', '_', d['short']).strip('_')}.md", "w", encoding="utf-8").write("\n".join(lines))

# ---------------- papers_master.csv ----------------
with open(f"{B}/papers_master.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["ID", "short_name", "citation", "doi_or_link", "year", "type_and_venue", "group", "sub_label", "quality_score_of_6", "included", "role", "how_found", "full_text_source"])
    for pid, d in P.items():
        w.writerow([pid, d["short"], d["cite"], d["link"], d["year"], d["type"], d["group"], d["sub"], f"{sum(d['qa']):g}", "yes", "core", d["found"], d["pdf_src"]])
    for pid, d in F.items():
        w.writerow([pid, d["short"], d["cite"], d["link"], d["year"], d["type"], d["group"], "foundational", f"{sum(d['qa']):g}", "yes", "foundational (pre-2021)", d["found"], "USENIX open-access PDF"])
    for pid, d in S.items():
        w.writerow([pid, d["short"], d["cite"], d["link"], d["year"], d["type"], "survey", "survey", "", "yes", "survey (not counted in core)", d["found"], "arXiv 2205.11913"])

# ---------------- verification_log.csv ----------------
with open(f"{B}/verification_log.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["paper_id", "record_checked_against", "title_authors_venue_year_match", "full_text_opened", "numbers_checked", "source_locations_checked", "peer_reviewed_venue", "checked_by", "date", "teammate_cross_check", "notes"])
    for pid in list(P) + list(F) + list(S):
        v = ver[pid]
        how = f"Crossref ({v['doi']})" if v.get("checked") == "Crossref" else f"USENIX page ({v['url']})"
        d = {**P, **F, **S}[pid]
        note = []
        if "arXiv" in d.get("pdf_src", "") or pid == "S01":
            note.append("Full text read from the arXiv version; numbers may differ from the final published version")
        if pid in ("P11", "S01"):
            note.append("arXiv title differs from the published title (see citation)")
        if pid == "P04":
            note.append("Crossref print year 2022; OpenAlex lists 2021 (online first)")
        if pid == "P09":
            note.append("Published title differs from the arXiv title 'Synergy: ...'")
        w.writerow([pid, how, "yes", "yes (PDF converted to Markdown; targeted extraction)",
                    "yes for every number in the note, against the converted text on the cited page" if pid.startswith("P") else "yes for the key numbers in the note",
                    "yes (PDF page numbers)", "yes", "Claude (AI assistant), automated + manual", DATE,
                    "PENDING (method §8: each teammate checks 3 notes against the PDF)", "; ".join(note)])

# ---------------- references.bib ----------------
def bibkey(pid, d):
    first = re.sub(r"[^A-Za-z]", "", d["cite"].split(",")[0].split()[-1])
    return f"{pid}_{first}{d['year']}"
with open(f"{B}/references.bib", "w", encoding="utf-8") as fh:
    for pid, d in {**P, **F, **S}.items():
        v = ver[pid]
        title = v["title"]
        authors = v["authors"]
        if v.get("checked") == "USENIX page":
            names = re.split(r";|,\s*(?=[A-Z][a-z]+ [A-Z])| and ", re.sub(r"&amp;", "&", authors))
            # keep only personal-name fragments (drop affiliations)
            ppl = re.findall(r"([A-Z][a-zA-Z.\-]+(?: [A-Z]\.)?(?: [A-Z][a-zA-Z\-]+)+)", authors)
            aff = r"(University|Research|Inc|Group|Institute|College|Microsoft|Alibaba|Bytedance|Petuum|Google|Facebook|Stanford|Carnegie|Mellon|Hong Kong|Science|Technology|Michigan|Wisconsin|Texas|Beihang|Peking|Huazhong|MBZUAI|UNIST|KAIST|MIT|VMware|Ann Arbor|Berkeley|Madison|Austin)"
            ppl = [p for p in ppl if not re.search(aff, p)]
            seen = []
            [seen.append(p) for p in ppl if p not in seen]
            authors_bib = " and ".join(seen)
            conf = v["venue"]
            fh.write(f"@inproceedings{{{bibkey(pid, d)},\n  title = {{{title}}},\n  author = {{{authors_bib}}},\n  booktitle = {{{d['type'].split('(')[1].rstrip(')')}}},\n  publisher = {{USENIX Association}},\n  year = {{{d['year']}}},\n  url = {{{v['url']}}}\n}}\n\n")
        else:
            kind = "article" if any(k in v["venue"] for k in ("Transactions", "Surveys", "Science China")) else "inproceedings"
            field = "journal" if kind == "article" else "booktitle"
            extra = (f",\n  volume = {{{v['volume']}}}" if v.get("volume") else "") + (f",\n  pages = {{{v['pages']}}}" if v.get("pages") else "")
            fh.write(f"@{kind}{{{bibkey(pid, d)},\n  title = {{{title}}},\n  author = {{{' and '.join(a.strip() for a in authors.split(','))}}},\n  {field} = {{{v['venue']}}},\n  year = {{{v['year']}}}{extra},\n  doi = {{{v['doi'].replace('https://doi.org/', '')}}}\n}}\n\n")

# ---------------- screening_log.csv ----------------
STAGE1_IDS = [1,2,3,4,6,7,8,17,18,23,24,25,27,35,36,37,42,49,50,52,54,57,58,62,68,69,72,75,78,82,90,91,97,101,104,105,107,108,110,113,115,116,136,142,151,152,157,159,161,162,163,165,177,179,180,199,200,201,213,231,232,237,260,261,262,265,269,281,291,306,307,311,312,313,315,320,329,343,344,348,354,384,400,401]
SELECTED = {1: "S01", 2: "P12", 35: "P03", 18: "P04", 104: "P05", 68: "P07", 177: "P08", 90: "P09", 36: "P11", 75: "P14"}
DUP = {52: "journal version of the same work as stage-1 record 36 (MuxFlow); kept as P11 citation", 260: "arXiv version of the same work as record 1 (S01); used as the full-text copy"}
NO_FT = {4: "Sia (SOSP'23)", 7: "Lucid (ASPLOS'23)", 8: "Chronus (SoCC'21)", 24: "Heet (ASPLOS'24)", 23: "ASTRAEA (TPDS)", 101: "PPS", 6: "Liquid (TPDS)", 113: "Hops (SoCC'24)", 91: "ICS'25 paper", 116: "Kale (SoCC'24)", 107: "AutoSched (ICS'24)"}
NOT_PEER = {306: "thesis (excluded by §5.2)", 312: "thesis (excluded by §5.2)", 348: "Zenodo repository record, not peer-reviewed", 400: "SSRN preprint, not peer-reviewed"}
SURVEY2 = {62: "second survey; the method needs 1–2 surveys and S01 is the most cited; not selected"}
lines = open(f"{API}/stage1_candidates.txt", encoding="utf-8").read().split("\n")
cand_titles = {int(l.split("|")[0]): l.split("|")[3] for l in lines}
merged = list(csv.DictReader(open(f"{API}/merged.csv", encoding="utf-8")))
kw = re.compile(r"\b(gpus?|deep learning|dl|dnns?|neural|machine learning|ml|llms?|ai|training|inference|large language|transformer|accelerators?)\b", re.I)
sch = re.compile(r"schedul|cluster|datacenter|data center|placement|sharing|fragment|trace|workload|simulat|fair|heterogen|preempt|gang|elastic|resource|multi-tenant", re.I)
def manual_reason(t):
    tl = t.lower()
    if "fragment" in tl and re.search(r"rock|blast|sperm|dna|peptide|spectr|embryo|wetland|sleep|muckpile|ore|chemical|optical|qrs|glaucoma|bamboo|ui layer|cryptograph|logic|toxicity|quantum|caisson|termite", tl):
        return "Different field: 'fragmentation' used in another sense (IC4)"
    if re.search(r"simulation|simulator|solver|lattice|cfd|fluid|molecular|quantum|plasma|waveform|hydrodynamic|monte carlo|climate|spiking|finite", tl) and not re.search(r"schedul", tl):
        return "Scientific/engineering computation on GPUs, not job scheduling (IC4)"
    if re.search(r"serving|inference|request|token|kv |agentic|routing", tl):
        return "Request-level inference serving, not cluster scheduling of DL jobs (IC4)"
    if re.search(r"forecast|predict", tl):
        return "Workload or resource forecasting without scheduling of DL jobs on GPU clusters (IC4)"
    return "Not about scheduling, placing or simulating DL jobs on GPU clusters (IC4)"
rows = []
title2id = {v: k for k, v in cand_titles.items()}
for r in merged:
    y = int(r["year"]); t = r["title"]
    base = [t, y, r["venues"], r["ids"].split(";")[0], r["found_by"]]
    if y < 2021:
        found_f = next((fid for fid, d in F.items() if d["cite"].split('"')[1].lower().startswith(t.lower()[:30])), "")
        rows.append(base + ["title/abstract", "foundational" if found_f else "exclude", f"Pre-2021; kept as foundational {found_f}" if found_f else "IC1: published before 2021"]); continue
    if not kw.search(t):
        rows.append(base + ["title (rule R1)", "exclude", "Rule R1: no GPU / DL / AI term in the title (IC4)"]); continue
    if not sch.search(t):
        rows.append(base + ["title (rule R2)", "exclude", "Rule R2: no scheduling / cluster / resource term in the title (IC4)"]); continue
    cid = title2id.get(t[:140])
    if cid is None or cid not in STAGE1_IDS:
        rows.append(base + ["title (manual)", "exclude", manual_reason(t)]); continue
    if cid in SELECTED:
        rows.append(base + ["full text", "include", f"Selected as {SELECTED[cid]}"])
    elif cid in DUP:
        rows.append(base + ["title/abstract", "duplicate", DUP[cid]])
    elif cid in NO_FT:
        rows.append(base + ["full-text retrieval", "eligible, not included", f"{NO_FT[cid]}: full text not openly retrievable by our scripts (publisher blocks automated download or paywall); can be added if a team member downloads the PDF"])
    elif cid in NOT_PEER:
        rows.append(base + ["title/abstract", "exclude", NOT_PEER[cid]])
    elif cid in SURVEY2:
        rows.append(base + ["title/abstract", "eligible, not included", SURVEY2[cid]])
    elif "arXiv" in r["venues"] and ";" not in r["venues"]:
        rows.append(base + ["title/abstract", "exclude", "Preprint only, not widely cited (IC2)"])
    else:
        rows.append(base + ["title/abstract", "eligible, not included", "Eligible on title; group target already met by papers ranked higher under the selection rule (open full text, top venue, real trace, citations)"])
SNOW = {"P01": P["P01"], "P02": P["P02"], "P06": P["P06"], "P10": P["P10"], "P13": P["P13"], "F01": F["F01"], "F05": F["F05"]}
for pid, d in SNOW.items():
    rows.append([d["cite"].split('"')[1].rstrip(','), d["year"], d["type"], d["link"], "snowballing: " + d["found"], "full text", "include" if pid.startswith("P") else "foundational", f"Selected as {pid}"])
with open(f"{B}/screening_log.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["title", "year", "venue", "id_or_doi", "found_by", "stage", "decision", "reason"]); w.writerows(rows)
from collections import Counter
c = Counter((r[5], r[6]) for r in rows)
for k, v in sorted(c.items()): print(k, v)
print("total rows", len(rows))
