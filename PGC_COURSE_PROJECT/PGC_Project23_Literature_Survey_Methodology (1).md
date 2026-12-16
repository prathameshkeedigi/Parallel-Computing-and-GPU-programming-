# Literature Survey: Method and Instructions

**Course:** Parallel and GPU Computing (26ECAC304), KLE Technological University, Hubballi
**Team:** A2 Batch, Team 2: Sumanth V Patil, Nilaksha Nath, Bachu Venkata Siva Jaideep, Prathamesh Eedigi
**Project 23:** GPU Cluster Scheduling Simulator for AI Workloads
**Level:** university course project (not research-level). The goal is to understand existing GPU cluster schedulers well enough to build and evaluate a working simulator, not to invent a new scheduling theory.
**Task:** a literature survey of papers on scheduling deep-learning jobs on GPU clusters, followed by a simulator built on that survey.
**Required for each paper:** the problem, the approach, the methodology, the results and the gap.
**Purpose of this document:** it is the plan the team follows: how to find papers, how many, how to read them, how to group them, how to check them, and what to hand in. It also lists the computing resources and the implementation approaches, so the survey and the build stay connected.

> **Note on scope.** The allocation sheet gives only the project title. The scope below is our reading of that title. Confirm the exact deliverables (simulator features, report format, demo) with the course faculty before finalising Section 12.

---

## 1. Key terms (use these words the same way in every note)

| Term | Meaning in this survey |
|:--|:--|
| **GPU cluster** | A set of nodes, each with several GPUs, shared by many users running AI jobs. |
| **Job** | One AI workload submitted to the cluster: a training run, a fine-tuning run or an inference service. It asks for a number of GPUs and runs for some duration. |
| **Gang scheduling** | A distributed training job needs **all** its GPUs at the same time, or it cannot start. |
| **Queueing delay / JCT** | JCT = job completion time (submit to finish). Queueing delay = time spent waiting before starting. |
| **Makespan** | Time to finish a whole batch of jobs. |
| **Utilisation / fragmentation** | Utilisation = share of GPUs busy. Fragmentation = free GPUs that exist but are scattered across nodes, so a multi-GPU job cannot use them. |
| **Preemption** | Pausing or killing a running job to give its GPUs to another job. |
| **Backfilling** | Letting small jobs jump ahead into gaps without delaying the job at the head of the queue. |
| **Fairness** | Each user or team gets a fair share of GPUs. Common measures: finish-time fairness, Jain's index, max-min fairness. |
| **Heterogeneity** | The cluster has mixed GPU types (e.g. V100, A100), and the same job runs at different speeds on each. |
| **Placement / locality** | Which exact GPUs and nodes a job gets. Jobs on one node usually run faster than jobs spread across nodes. |
| **Trace** | A recorded log of real jobs (arrival time, GPUs requested, duration, status) from a real cluster. We replay it in the simulator. |
| **Discrete-event simulation (DES)** | A simulation that jumps from event to event (job arrives, job finishes) instead of ticking every second. |
| **Baseline** | The method a paper (or we) compare against, e.g. FIFO, shortest-job-first, Tiresias. |

---

## 2. Method we follow

We use a **lighter version of the standard systematic literature review**, suited to a course project. It is based on:

1. **Kitchenham & Charters (2007), "Guidelines for performing Systematic Literature Reviews in Software Engineering"**: review protocol, inclusion and exclusion criteria, quality assessment, data extraction.
2. **Wohlin (2014), "Guidelines for snowballing in systematic literature studies" (EASE 2014)**: finding more papers through reference lists (backward) and citing papers (forward).
3. A simple **found → screened → read → included** count, in the spirit of PRISMA 2020 (Page et al., BMJ 2021), without the full diagram.

The process has **6 steps** (sections 4 to 9).

---

## 3. How many papers

| | Count |
|:--|:--|
| **Core papers** (fully extracted and verified) | **15** (minimum 12) |
| Foundational papers (older than 5 years, allowed because the field's key schedulers are from 2018–2020, clearly labelled) | up to 5 |
| Survey papers (used to find papers and check our grouping, not counted in the 15) | 1–2 |

**Time window for core papers:** January 2021 to November 2026. This is a short list on purpose; 15 papers read properly is better than 30 skimmed.

**Target spread across groups:**

| Group | Topic | Target |
|:-:|:--|:-:|
| G1 | **Scheduling policies** for DL jobs on GPU clusters (FIFO/SJF/LAS, gang scheduling, preemption, backfilling, adaptive scheduling) | 5 |
| G2 | **Fairness and heterogeneity** (fair-share, finish-time fairness, mixed GPU types) | 3 |
| G3 | **GPU sharing and placement** (packing, locality, fragmentation, multi-tenant interference) | 3 |
| G4 | **Workload characterisation and traces** (what real GPU clusters look like) | 2 |
| G5 | **Simulators and evaluation tools** for schedulers | 2 |
| | **Total** | **15** |

**G1 and G5 matter most:** G1 gives the policies we implement, and G5 shows how others built and validated simulators. If you cannot find enough good papers in a group, record how many you found and where you searched. Do not fill the gap with weak papers.

---

## 4. Step 1: Search

### 4.1 Where to search
- Google Scholar and Semantic Scholar (start here; also to find the published version of an arXiv paper)
- arXiv
- ACM Digital Library
- IEEE Xplore
- USENIX proceedings (OSDI, NSDI, ATC) and ACM/IEEE venues such as EuroSys, SOSP, ASPLOS, SC. Most GPU-scheduler papers appear here.
- SpringerLink / ScienceDirect (only if needed)

### 4.2 Search strings (adapt the syntax to each database)
```text
S1: ("GPU cluster" OR "GPU datacenter") AND ("scheduling" OR "scheduler")
    AND ("deep learning" OR "DNN training" OR "AI workloads")

S2: ("gang scheduling" OR "preemptive scheduling" OR "backfilling")
    AND ("deep learning" OR "GPU")

S3: ("fairness" OR "finish-time fairness" OR "heterogeneity-aware")
    AND ("GPU cluster" OR "deep learning jobs") AND "scheduling"

S4: ("GPU sharing" OR "GPU packing" OR "fragmentation" OR "job placement")
    AND ("deep learning" OR "cluster")

S5: ("workload trace" OR "cluster trace" OR "workload characterization")
    AND ("GPU" OR "deep learning")

S6: ("scheduler simulator" OR "simulation") AND ("GPU cluster" OR "deep learning scheduling")
```

### 4.3 Record every search
Keep a **search log** with one row per search: database, exact string, date of search, number of results. This makes the survey repeatable.

### 4.4 Snowballing
For every included G1 paper, check its **reference list** (backward) and the papers that **cite it** using Google Scholar's "Cited by" (forward). Stop when one round finds nothing new. For this topic, one round is usually enough.

### 4.5 Seed papers to start from
These are well-known papers in this area. **Verify each one (title, authors, venue, year) before using it**, the same as any other paper. Do not trust the details below from memory; open the paper.

| Paper | Venue / year (to verify) | Group |
|:--|:--|:-:|
| *Gandiva: Introspective Cluster Scheduling for Deep Learning* (Xiao et al.) | OSDI 2018 | G1 (foundational) |
| *Tiresias: A GPU Cluster Manager for Distributed Deep Learning* (Gu et al.) | NSDI 2019 | G1 (foundational) |
| *Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads* (Jeon et al., Microsoft "Philly") | USENIX ATC 2019 | G4 (foundational) |
| *Themis: Fair and Efficient GPU Cluster Scheduling* (Mahajan et al.) | NSDI 2020 | G2 (foundational) |
| *Heterogeneity-Aware Cluster Scheduling Policies for Deep Learning Workloads* (Gavel, Narayanan et al.) | OSDI 2020 | G2 (foundational) |
| *Pollux: Co-adaptive Cluster Scheduling for Goodput-Optimized Deep Learning* (Qiao et al.) | OSDI 2021 | G1 |
| *Characterization and Prediction of Deep Learning Workloads in Large-Scale GPU Datacenters* (Helios, Hu et al.) | SC 2021 | G4 |
| *MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters* (Weng et al., Alibaba) | NSDI 2022 | G4 / G3 |
| *Looking Beyond GPUs for DNN Scheduling on Multi-Tenant Clusters* (Synergy, Mohan et al.) | OSDI 2022 | G3 |
| *Blox: A Modular Toolkit for Deep Learning Schedulers* (Agarwal et al.) | EuroSys 2024 | G5 |
| *Deep Learning Workload Scheduling in GPU Datacenters: A Survey* (Ye et al.) | ACM Computing Surveys, 2024 | Survey |

These are starting points only. Further G1, G3 and G5 papers (for example ElasticFlow, Lucid, Shockwave, Sia) must be found through the searches and snowballing, then verified like any other paper.

---

## 5. Step 2: Screening (inclusion and exclusion)

### 5.1 Include a paper only if **all** of these hold
1. Published **2021–2026** (except the labelled foundational papers).
2. A **peer-reviewed** journal or conference paper. An arXiv preprint is allowed only if widely cited or with no published version; mark it "preprint".
3. In **English**, with the **full text** available to us.
4. About scheduling, placing or simulating **AI / deep-learning jobs on GPU clusters**.
5. Fits one of the groups G1–G5.
6. Reports a **method and an evaluation** (simulation, trace replay or real deployment).

### 5.2 Exclude
- Papers about scheduling **inside one GPU** (warp or kernel scheduling) with no cluster-level view.
- Pure CPU / HPC job scheduling with no AI or GPU angle.
- Duplicates: keep the most complete version (usually the journal version).
- Theses, blogs, white papers, slides.

### 5.3 Two-stage screening
- **Stage 1:** title and abstract: include, exclude or unsure.
- **Stage 2:** full text for every "include" and "unsure".

For **every** excluded paper, write the reason in one line (e.g. "no evaluation", "single-GPU only").

### 5.4 Counts (report at the end)
```text
Records found in databases:         ___
Records found by snowballing:       ___
Duplicates removed:                 ___
Screened by title/abstract:         ___   excluded: ___
Read in full text:                  ___   excluded: ___ (with reasons)
Included in the survey:             ___
```

---

## 6. Step 3: Quality assessment

Score every included paper with these 6 questions: **1 = yes, 0.5 = partly, 0 = no.**

| # | Question |
|:-:|:--|
| Q1 | Is the problem clearly defined? |
| Q2 | Is the scheduling method (policy, algorithm, cost model) fully described? |
| Q3 | Does it use a **real workload trace** (Philly, Helios, Alibaba PAI, etc.) or a real cluster, not only made-up jobs? |
| Q4 | Does it compare against clear baselines (FIFO, SJF, Tiresias, etc.)? |
| Q5 | Are results reported as **numbers** (JCT, makespan, utilisation, fairness)? |
| Q6 | Do the authors discuss limitations, or is code/data available? |

- A paper with **total < 3** is still listed but goes into a "lower quality" note and is not a main source.
- Write the scores in the master sheet (section 10).

---

## 7. Step 4: Data extraction (the same fields for every paper)

Use **one note file per paper** with exactly these fields. **Every factual field must say where in the paper it comes from** (section, page, table or figure).

```markdown
# P07 — <short name of the scheduler>

**Full citation:** authors, title, venue, year
**DOI / link:** (must open the paper's publisher or arXiv page)
**Type:** journal / conference / preprint     **Group:** G1–G5
**Quality score:** __ / 6

## 1. Problem addressed
What exact problem they solve, in 2–4 sentences.  [Source: Sec __, p. __]

## 2. Approach (the core idea)
The main idea in 2–4 sentences.  [Source: Sec __]

## 3. Methodology
- Scheduling decision: which job runs / how many GPUs / which GPUs (placement) / preempt or not
- Policy type: heuristic / optimisation (LP, ILP) / learning-based / hybrid
- Job model: gang-scheduled? elastic? preemptible? known or predicted duration?
- Cluster model: number of nodes/GPUs, GPU types, homogeneous or heterogeneous
- Fairness / objective: what is being optimised (JCT, makespan, fairness, utilisation, cost)
- Workload trace / dataset used:
- Simulator or real cluster (and its size):
- Baselines compared:
[Source: Sec __, p. __]

## 4. Results (numbers only, copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Avg JCT | e.g. "x % lower" | baseline name | Table __ / Fig __ |
| Makespan | | | |
| GPU utilisation | | | |
| Fairness | | | |

## 5. Gap
- **Gap stated by the authors** (limitations / future work), quoted or close to the text:  [Source: Sec __]
- **Gap we observe** (our own reasoning, clearly labelled as ours):

## 6. Relevance to our simulator
One or two lines: which policy, metric, trace format or design idea we can reuse.
```

**Rules for extraction:**
- If the paper does not give a value, write **"Not stated in paper"**. Never estimate or fill it in.
- Copy numbers **exactly** as printed, with the table or figure number.
- Keep "gap stated by authors" and "gap we observe" separate.

---

## 8. Step 5: Verification (required for every paper)

Tick all items for every paper:

- [ ] The **DOI or link opens the real paper**, and the title, authors, venue and year match exactly.
- [ ] The **PDF was opened and read**; the note is not written from the abstract alone.
- [ ] **Every number** in "Results" was checked against the table or figure it cites.
- [ ] **Every source location** (section or page) is correct.
- [ ] The venue is a real peer-reviewed venue.

Record this in a **verification log**: paper ID, DOI checked (yes/no), numbers checked (yes/no), checked by, date, notes.

**Cross-check:** teammates swap notes. Each person checks **at least 3 papers written by someone else** against the PDFs.

### Using AI tools (allowed, with these rules)
- **Allowed:** uploading a PDF you downloaded and asking for a summary of **that PDF**; helping to word notes; helping to find search terms.
- **Not allowed as a source:** asking an AI to "list papers on X" and using that list directly. AI tools often produce titles, authors, DOIs or numbers that do not exist or are slightly wrong. Every paper must be found and opened on the publisher site, arXiv or Google Scholar.
- After an AI summarises a PDF, **check every number and claim against the PDF** before putting it in the note.

---

## 9. Step 6: Grouping and synthesis

### 9.1 Grouping
Put each paper in **one main group** (G1–G5). Inside the groups, add sub-labels:
- **G1:** FIFO/SJF-style queue policies / least-attained-service (LAS) / preemptive / elastic or adaptive resource scaling / learning-based.
- **G2:** max-min or fair-share / finish-time fairness / heterogeneity-aware.
- **G3:** GPU packing and sharing / topology and locality-aware placement / fragmentation reduction.
- **G4:** trace analysis / job-duration prediction.
- **G5:** discrete-event simulator / modular scheduler toolkit / real-cluster replay.

If a paper fits two groups, choose the main one and mention the second in its note.

### 9.2 Comparison table per group
One row per paper:

| ID | Year | Approach (1 line) | Policy / algorithm | Decision (order / size / placement) | Cluster type | Trace | Main result | Main gap |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|

### 9.3 Synthesis: what the survey must conclude
1. **What has been done:** the main trends per group (from FIFO and heuristics to fairness, heterogeneity and adaptive scheduling).
2. **What works best and under which conditions,** using only the reported numbers.
3. **Common gaps.** Questions to check for every G1–G3 paper:
   - Does it assume job durations are known? What if they are only predicted?
   - Does it handle **gang scheduling and fragmentation** together?
   - Does it support **heterogeneous GPUs**?
   - Does it include **fairness**, or only average JCT?
   - Does it use a **real trace**, or synthetic jobs?
   - Was it tested on a **real cluster**, or only in simulation? How large?
4. **Candidate gaps for our project:** 2–3 gaps that a course-level simulator can realistically address (e.g. "compare several known policies fairly under one simulator and one trace"), each linked to the papers that show the gap.

---

## 10. What to hand over

```text
PGC_Project23/
└── literature_survey/
    ├── Literature_Survey_Report.md   (the final report: sections in 10.1)
    ├── papers_master.csv             (ID, citation, DOI, year, venue, type, group, sub-label, quality score, included yes/no)
    ├── search_log.csv                (one row per search, section 4.3)
    ├── screening_log.csv             (every screened paper + include/exclude + reason)
    ├── verification_log.csv          (section 8)
    ├── references.bib                (all citations, same IDs as the master sheet)
    └── notes/
        ├── P01_<shortname>.md
        └── ...
```
Keep **PDFs in a local folder only** (not pushed to GitHub); most are copyrighted.

### 10.1 Sections of the final report
1. Introduction: why GPU cluster scheduling matters for AI workloads.
2. Background: GPU clusters, gang scheduling, JCT, fairness, heterogeneity, simulation.
3. Survey method: databases, search strings, criteria, quality assessment, counts.
4. Taxonomy: a diagram of groups G1–G5 and their sub-labels.
5. One section per group: a short summary + the comparison table.
6. Synthesis: trends, what works, common gaps.
7. Gaps our simulator will address.
8. Threats to validity: limits of our search (paywalls, English-only, small paper count).
9. References.

---

## 11. Computational resources (minimum and recommended)

**Key point:** a GPU cluster *scheduling simulator* does **not** need a GPU cluster. It is a discrete-event program that pretends the GPUs exist. It runs on a normal laptop. Real GPU access is optional and only used for a small validation step.

### 11.1 Resource tiers

| | **Tier 1: Minimum (enough to pass)** | **Tier 2: Recommended** | **Tier 3: Optional stretch** |
|:--|:--|:--|:--|
| **CPU** | 4 cores, any modern laptop | 8 cores | 8–16 cores (lab PC or server) |
| **RAM** | 8 GB | 16 GB | 32 GB |
| **Disk** | 5 GB free | 10 GB | 20 GB (for large traces) |
| **GPU** | **None needed** | Free Google Colab or Kaggle GPU (typically a T4, 16 GB) for the optional calibration step | Any CUDA GPU in the department lab, ≥ 4 GB (e.g. GTX 1650 class or better) |
| **OS / software** | Python 3.10+, NumPy, pandas, matplotlib, SimPy (optional) | + `multiprocessing` / joblib for parallel sweeps | + PyTorch with CUDA, Docker |
| **Simulated cluster** | e.g. 8 nodes × 4 GPUs = 32 GPUs | e.g. 16 nodes × 8 GPUs = 128 GPUs, mixed V100/A100 | 64+ nodes, 500+ GPUs |
| **Trace size** | A few thousand jobs (a subset of Helios or Philly) | 10k–50k jobs | Full public trace |
| **Run time per experiment** | Seconds to a few minutes | Seconds to minutes | Minutes to an hour |

The simulated GPUs (V100, A100, etc.) are just **numbers in a config file** (relative speed, memory). Nobody needs to own them.

> Trace file sizes vary. Check the size of the Philly, Helios and Alibaba PAI trace downloads before starting, and use a filtered subset if a file is too big for 8 GB of RAM.

### 11.2 Where the "parallel and GPU computing" part comes in
This is a PGC course, so the project should visibly use parallelism, not only simulate it. Cheap ways to do that, in order of effort:

1. **Parallel experiment sweeps (CPU, easy).** Each simulation run is independent. Run many (policy × trace × cluster size) combinations at once with `multiprocessing` or joblib, and report the speed-up against a serial run.
2. **Parallel trace pre-processing (CPU, easy).** Parse and clean large trace files in chunks across cores.
3. **GPU micro-benchmark for calibration (optional, needs one GPU).** Train a small model (e.g. ResNet-18 on CIFAR-10) on 1 GPU, alone and with 2 jobs sharing the GPU, and measure the slowdown. Use these measured numbers as the "interference" or "speed" parameters in the simulator, so it is grounded in a real measurement.
4. **GPU-accelerated simulation (hard, stretch only).** Vectorising the simulator on a GPU is not worth it at course scale. Mention it as future work.

---

## 12. Implementation approaches

Choose **one** approach as the main path. Decide after the survey (step 3) using the table below.

| | **A. Custom Python event-queue simulator** | **B. SimPy-based simulator** | **C. Extend an existing toolkit** (e.g. Blox, or the open-source simulator of a published scheduler) | **D. Real mini-testbed** |
|:--|:--|:--|:--|:--|
| **Idea** | Write the event loop yourself with a priority queue (`heapq`): events are arrive, start, finish. | Same, but use the SimPy library for processes and resources. | Start from published, open-source code and add your policies and metrics. | Run real PyTorch jobs on one GPU and schedule them with a script. |
| **Effort** | Low–medium | Low–medium | Medium (time spent reading someone else's code) | High |
| **Control** | Full | Good | Limited by the tool's design | Full but tiny scale |
| **Learning value** | High: you understand every line | Good | Medium | High, but not a cluster |
| **Risk** | Bugs in your own event logic | SimPy's model suits generic queues, GPU gang and placement logic is still yours | Setup and dependency problems; may not match your course scope | Not a cluster; cannot test scheduling at scale |
| **Needs a GPU?** | No | No | Usually no | Yes |
| **Fit for a course project** | **Best default** | Good alternative | Fine if one member enjoys reading code | Only as a small calibration add-on to A or B |

**Recommended plan:** Approach **A (or B)** as the core, plus the **parallel sweeps** from 11.2, plus an **optional single-GPU calibration** (approach D in miniature).

### 12.1 What the simulator should contain (minimum viable)
- **Cluster model:** nodes, GPUs per node, GPU type (speed factor), free/busy state.
- **Job model:** job ID, user/team, submit time, GPUs requested, duration, (optional) priority.
- **Trace loader:** reads a public trace into the job model.
- **Scheduler interface:** one function that, at each event, decides which waiting jobs to start and where. Every policy plugs into this.
- **Policies to implement (pick 4–5):**
  1. FIFO (baseline)
  2. Shortest-Job-First (needs duration; use trace duration as an "oracle")
  3. FIFO with backfilling
  4. Fair-share across users/teams
  5. Tiresias-style least-attained-service with preemption (stretch)
  6. Heterogeneity-aware placement (stretch)
- **Placement options:** first-fit, best-fit (pack tightly to reduce fragmentation), locality-aware (prefer one node).
- **Metrics:** average and 95th-percentile JCT, queueing delay, makespan, GPU utilisation, fragmentation, fairness (Jain's index).
- **Outputs:** CSV of per-job results, plots (JCT CDF, utilisation over time), a comparison table across policies.

### 12.2 Evaluation plan
1. **Sanity tests:** tiny hand-made traces whose correct answer you can compute by hand.
2. **Trace replay:** run each policy on the same trace subset and compare metrics.
3. **Sensitivity:** vary cluster size, load (arrival-rate scaling) and the share of multi-GPU jobs.
4. **Compare to the papers:** check that your trends (e.g. backfilling beats FIFO on utilisation) agree with the published ones. Say so honestly when they do not.

### 12.3 Suggested work split (4 members)
| Member | Main task |
|:--|:--|
| 1 | Literature search, screening log, G1 notes |
| 2 | G2–G3 notes, verification checks of others' notes |
| 3 | Trace loader and cluster/job model |
| 4 | Scheduler policies, metrics and plots |

Everyone reads at least 3 papers from outside their own group and cross-checks 3 notes. The report is written together.

---

## 13. Order of work

1. Read this document and the key terms (section 1). Confirm scope with faculty.
2. Run the searches and fill in the search log (section 4).
3. Screen the results and keep the screening log (section 5). **Agree on the final 15 papers and the implementation approach (section 12) before detailed reading.**
4. Read each included paper in full, score it, write its note (sections 6 and 7).
5. Verify each note and fill in the verification log (section 8).
6. Group the papers, build comparison tables, write the report (sections 9 and 10).
7. Build the simulator using the policies and metrics from the survey (section 12), run the experiments, and finish the project report.

**Share progress after step 3** (included papers with group and DOI, plus the chosen approach) so papers or the plan can be swapped early.
