# Literature Survey — Project 23: GPU Cluster Scheduling Simulator for AI Workloads

This folder follows the team's method document `../PGC_Project23_Literature_Survey_Methodology (1).md`. The final report is **[Literature_Survey_Report.md](Literature_Survey_Report.md)**.

## Result in one view

| | Count |
|:--|:--|
| Records downloaded from OpenAlex + arXiv (S1–S6) | 1,689 → 1,421 after duplicates |
| Added by snowballing | 7 |
| Core papers (2021–2026), all verified | 14 (G1 5, G2 3, G3 3, G4 2, G5 1) |
| Foundational papers (2018–2020) | 5 |
| Survey | 1 |

## Folder contents

| Path | What it is |
|:--|:--|
| `Literature_Survey_Report.md` | Final report: method, counts, groups, synthesis, gaps, references |
| `papers_master.csv` | One row per included paper: ID, citation, link, year, venue, group, quality score, how found |
| `search_log.csv` | Every search: database, exact query, date, number of results |
| `screening_log.csv` | Every screened record, with its decision and reason (1,428 rows) |
| `verification_log.csv` | Record check (Crossref / USENIX), full text opened, numbers checked, teammate check (pending) |
| `references.bib` | BibTeX for all 20 papers, keys start with the paper ID |
| `notes/` | One note per paper (problem, approach, methodology, results with page, gap, relevance) |
| `markdown_papers/` | Each paper converted from PDF to Markdown, with page markers |
| `papers/` | Downloaded PDFs (**local only, ignored by `.gitignore`**; copyrighted) |
| `scripts/` | The pipeline used (see below) |

## Pipeline (how this was made)

1. `scripts/search.py` — runs S1–S6 on OpenAlex and arXiv and writes `search_log.csv`.
2. `scripts/merge.py` — merges and de-duplicates the hits by normalised title.
3. Title screening — rules R1/R2, then a manual title check (reasons in `screening_log.csv`).
4. `scripts/download.py` — downloads the selected PDFs from USENIX or arXiv into `papers/`.
5. `scripts/pdf_to_markdown.py` — converts each PDF to Markdown (pymupdf4llm), as in the CC survey.
6. `scripts/extract.py` — pulls the abstract and the results, setup and limitation sentences, with page numbers, from the Markdown.
7. `scripts/verify.py` — checks each record against Crossref or the USENIX paper page.
8. `scripts/build_survey.py` + `scripts/papers_data.py` — write the notes, master sheet, logs and BibTeX.

Run the scripts with `python -P` from this folder. They need `pymupdf4llm` (`pip install --user pymupdf4llm`).

## Still to do (team)

- **Cross-check (method §8):** each member checks at least 3 notes against the PDFs and updates the `teammate_cross_check` column of `verification_log.csv`.
- Check the fields marked "Not captured in our extract" in the PDFs before using them in the final report.
- Optional: download in a browser the 11 eligible papers that scripts could not fetch (e.g. Sia, Lucid, Chronus; listed in `screening_log.csv`) and decide whether any should replace a current paper.
