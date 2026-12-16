# Literature Survey Report — GPU Cluster Scheduling Simulator for AI Workloads

**Course:** Parallel and GPU Computing (26ECAC304), KLE Technological University, Hubballi
**Project 23** · A2 Batch, Team 2
**Method followed:** `../PGC_Project23_Literature_Survey_Methodology (1).md` (the team's method document), with the deviations listed in §3.7.
**Date of searches and verification:** 10 December 2026

> **How to read the numbers in this report.** Each number is copied from a paper and carries a reference of the form [P10, p3]. This means paper P10, page 3 of the downloaded PDF. For USENIX papers the PDF has a cover page, so PDF page 2 is printed page 1. The full record of every number is in `notes/`.

---

## 1. Introduction

Deep-learning (DL) training jobs run on shared GPU clusters. A cluster scheduler decides which waiting job runs next, how many GPUs it receives and which GPUs it is placed on. These decisions change job completion time (JCT), GPU utilisation and fairness between users. Production studies show that the problem is real:
- In Microsoft's Philly cluster, the hardware utilisation of GPUs in use was around 52 % on average [F03, p3].
- In an Alibaba cluster that shares GPUs, 21–42 % of the unallocated GPU resources were fragments that the current workload could not use [P10, p3].

This survey reviews how recent work schedules DL jobs on GPU clusters and how that work is evaluated. Its purpose is to choose the policies, metrics, traces and simulator design for the team's simulator.

**Survey questions**
- SQ1 Which scheduling policies are used for DL jobs on GPU clusters, and what do they optimise?
- SQ2 How do recent schedulers handle fairness, heterogeneous GPUs, GPU sharing and fragmentation?
- SQ3 Which public traces and simulators are available, and how are simulators validated?
- SQ4 Which gaps can a course-level simulator realistically address?

## 2. Background

| Term | Meaning |
|:--|:--|
| Job, JCT | One training run; JCT = time from submission to finish. Queueing delay = time spent waiting before the start. |
| Gang scheduling | A distributed job needs all its GPUs at the same time. In the Alibaba PAI trace, about 85 % of task instances have such a requirement [P13, p5]. |
| Fragmentation | Free GPUs exist but are scattered, so a multi-GPU job cannot use them. In Philly, fragmentation caused 59.4 % of the delays of 2–4 GPU jobs and 97.9 % of those of jobs with more than 8 GPUs [F03, p6]. |
| Preemption, LAS | Pausing a running job to give its GPUs to another. Least-attained-service (LAS) runs first the jobs that have received the least service; Tiresias uses this idea because DL job durations are hard to know in advance [F02, p2]. |
| Heterogeneity | Mixed GPU types. ResNet-50 runs nearly 10× faster on a V100 than on a K80, while A3C gains only 2× [F05, p2]. |
| Placement / locality | Which GPUs a job receives. 2-GPU jobs split across servers slowed down by up to 47 % (ResNet-50) [F01, p5]. |
| Trace, DES | A trace is a log of real jobs replayed in a simulator. A discrete-event simulator jumps from event to event (arrive, start, finish). |

## 3. Survey method

### 3.1 Databases
The method lists Google Scholar, Semantic Scholar, arXiv, ACM DL, IEEE Xplore and USENIX. Access on the search date:

| Source | Used? | Reason |
|:--|:--|:--|
| **OpenAlex** (indexes ACM, IEEE, USENIX, Springer, arXiv) | Yes | Open API that supports the boolean strings exactly |
| **arXiv** API | Yes | Open API |
| **USENIX** proceedings pages | Yes | Full text and records of OSDI, NSDI and ATC papers |
| **Crossref** | Yes (verification only) | DOI records |
| Semantic Scholar | No | API returned "Too Many Requests" without an API key |
| dblp | No | Returned a "not a bot" check page to scripted requests |
| Google Scholar | No | Redirects scripted requests |
| ACM DL (full text) | No | Returned HTTP 403 to scripted downloads |

### 3.2 Search strings
Strings S1–S6 of the method (§4.2) were run unchanged in meaning on OpenAlex (title + abstract) and arXiv (abstract). The exact query text, date and counts are in `search_log.csv`.

| String | Topic | OpenAlex (all years) | arXiv (all years) | Records downloaded |
|:--|:--|--:|--:|--:|
| S1 | GPU cluster scheduling for DL | 195 | 35 | all 2018–2026 OpenAlex + arXiv |
| S2 | Gang / preemptive / backfilling | 160 | 21 | all 2018–2026 OpenAlex + arXiv |
| S3 | Fairness / heterogeneity | 59 | 11 | all 2018–2026 OpenAlex + arXiv |
| S4 | Sharing / packing / fragmentation / placement | 17,137 | 2,274 | top 200 OpenAlex + top 500 arXiv |
| S5 | Workload traces | 336 | 34 | top 200 OpenAlex + all arXiv |
| S6 | Simulators | 673 | 95 | top 200 OpenAlex + all arXiv |

S4 is very broad because the single word "fragmentation" matches many unrelated fields (e.g. rock blasting, DNA). For S4–S6 only the most relevant records were downloaded (§3.7).

### 3.3 Snowballing
Backward snowballing (reference lists of included papers, method §4.4) added 7 papers that the database searches did not return, probably because their abstracts are not indexed: P01, P02, P06, P10, P13, F01 and F05. Each one is cited by at least one included paper (listed in its note). One round found nothing further for G5: the reference list of Blox (P14) gave no other GPU-cluster simulator paper.

### 3.4 Screening (inclusion criteria IC1–IC6 of the method §5)
- **Stage 1 (titles).** Two written rules were applied first, then each remaining title was read:
  - **R1** excludes titles with no GPU, DL or AI term;
  - **R2** excludes titles with no scheduling, cluster or resource term.
- **Stage 2 (full text)** was done for the selected papers. The other eligible records were not taken to full text once a group's target was filled (deviation, §3.7).
- **Selection rule** used to rank eligible papers, in order:
  1. peer-reviewed at a recognised systems or HPC venue, or in a journal;
  2. full text openly available;
  3. uses a real trace or a real cluster;
  4. citation count (OpenAlex);
  5. coverage of the groups.
- Every record and its reason are in `screening_log.csv`.

### 3.5 Counts

```text
Records downloaded from databases:          1,689
Records found by snowballing:                   7
Duplicates removed:                           268   (1,689 → 1,421 unique)
Excluded: published before 2021 (IC1):        478   (3 of these kept as foundational F02–F04)
Screened by title (2021–2026):                943
   excluded by rule R1:                       337
   excluded by rule R2:                       160
   excluded on reading the title:             362
   stage-1 includes:                           84
      duplicates (other version of same work):  2
      thesis / not peer-reviewed record:        4
      preprint only, not widely cited (IC2):   11
      second survey (one is enough):            1
      eligible, full text not retrievable:     11
      eligible, not selected (targets met):    45
      selected:                                10   (9 core + 1 survey)
Included in the survey:                        20   = 14 core + 5 foundational + 1 survey
```

### 3.6 Quality assessment and verification
- **Quality.** Each paper was scored on Q1–Q6 of the method (§6). All 14 core papers score 4.5 or more out of 6 (scores in `papers_master.csv` and each note).
- **Extraction.** Each PDF was converted to Markdown with page markers (`scripts/pdf_to_markdown.py`, pymupdf4llm). Facts were taken from targeted extraction of the abstract, results, setup and limitation sentences (`scripts/extract.py`), not from a cover-to-cover reading.
- **Verification.**
  - Every record (title, authors, venue, year) was checked against Crossref (DOI papers) or the USENIX paper page (USENIX papers have no DOI). All 20 matched.
  - Every number in the notes was checked against the converted text on the cited page.
  - Details are in `verification_log.csv`.
- **Teammate cross-check (method §8) is still pending.** Each member should check 3 notes against the PDFs.

### 3.7 Deviations from the method (stated openly)
1. **Databases:** OpenAlex and arXiv were used in place of Google Scholar, Semantic Scholar, dblp and the ACM/IEEE search pages, which block scripted access (§3.1).
2. **Partial download for S4–S6:** only the top 200 records by relevance were downloaded from OpenAlex, because of the free API budget. Some relevant papers may have been missed; snowballing partly compensates.
3. **Stage 2 was limited to the selected papers.** The other eligible records are listed with the reason "targets met" rather than read in full.
4. **Full text not retrievable:** 11 eligible papers (e.g. Sia, Lucid, Chronus) are published by ACM or IEEE, whose sites block scripted downloads. They can replace current papers if a team member downloads the PDFs in a browser.
5. **arXiv versions:** 9 papers were read in their arXiv version (P03, P04, P05, P07, P08, P11, P12, P14, S01). Numbers may differ slightly from the published versions. For P11 and S01, the arXiv title differs from the published title.
6. **G5 has 1 paper instead of 2.** The method says not to fill a group with weak papers. No second peer-reviewed GPU-cluster simulator paper was found.
7. **Core papers: 14 instead of 15** (the minimum in the method is 12).
8. **AI assistance:** the searches, extraction and record checks were run by an AI assistant (Claude) using scripts. No paper was taken from an AI-generated list: every paper comes from a database result or a reference list, and was downloaded and opened. This follows the method's AI rules (§8).

## 4. Taxonomy

```text
                 Scheduling DL jobs on GPU clusters
                                │
   ┌──────────────┬─────────────┼───────────────┬──────────────┐
   G1 Policies     G2 Fairness &  G3 Sharing &    G4 Traces      G5 Simulators
   (when / how     heterogeneity  placement       (what real     (how to test
    many GPUs)     (who gets      (which GPUs)    clusters look   schedulers)
                   which GPUs)                    like)
   ├ adaptive/     ├ fair-share/   ├ CPU/memory    ├ trace         └ modular
   │ elastic:      │ fairness:     │ with GPUs:    │ analysis:       toolkit:
   │ P01 P02 P03   │ P06 (F04)     │ P09           │ P12 P13 (F03)   P14
   ├ learning-     ├ heterogeneity ├ fragmentation:└ duration
   │ based:        │ -aware:       │ P10             prediction:
   │ P04 P05       │ P07 P08 (F05) └ GPU sharing:    P12 P13
   └ LAS/preempt:                    P11 (F01)
     (F02)
```
Foundational papers are shown in brackets.

## 5. Groups

### 5.1 G1 — Scheduling policies
Older schedulers fixed each job's GPU count. Tiresias showed that LAS-style scheduling without known durations improves average JCT by up to 5.5× over a YARN-based production scheduler [F02, p2]. Recent work makes the GPU count elastic, or learns the policy.

| ID | Year | Approach (1 line) | Decision | Cluster | Trace | Main result | Main gap |
|:--|:--|:--|:--|:--|:--|:--|:--|
| P01 Pollux | 2021 | Re-assigns GPUs and batch size to maximise goodput | GPUs + batch size | testbed + simulator | Microsoft trace, 160 jobs [p11] | Avg JCT 37–50 % lower [p2] | No GPU heterogeneity [p4] |
| P02 AFS | 2021 | Elastic share balancing efficiency and short-job priority | GPU share per event | 64-GPU cluster [p20] | 11 real DLT traces [p4] | Avg JCT up to 3.1× better than Tiresias-L [p2] | Identical GPUs assumed [p5] |
| P03 ONES | 2021 | Online evolutionary search of batch size | batch size / GPUs | 64 GPUs, Longhorn [p8] | custom traces [p8] | Avg JCT 45.6 % lower than Tiresias [p9] | Not a public trace |
| P04 MARL | 2022 | Multi-agent RL + GNN placement on GPU groups | placement | testbed + simulation | Google arrival pattern [p8] | Avg JCT ≥ 24.3 % better [p9] | Non-DL arrival trace |
| P05 Mirage | 2023 | RL provisioner for chained jobs on Slurm | submission time | 3 TACC GPU clusters [p2] | 20- and 5-month traces [p2] | Interruption 17–100 % lower [p1] | One model per cluster [p2] |

### 5.2 G2 — Fairness and heterogeneity
Themis defined finish-time fairness [F04, p2], and Gavel made policies heterogeneity-aware [F05, p2]. Recent work handles jobs whose needs change during training, users who misreport speedups, and clusters without profiling information.

| ID | Year | Approach | Decision | Cluster | Trace | Main result | Main gap |
|:--|:--|:--|:--|:--|:--|:--|:--|
| P06 Shockwave | 2023 | Dynamic market + prediction of job adaptation | GPUs per round | 32 GPUs; sim 256 [p3] | derived from real systems [p3] | Makespan 1.3×, fairness 2× better [p2] | Linear-slowdown assumption [p4] |
| P07 OEF | 2024 | Fair, strategy-proof allocation over GPU types | GPU type + placement | 24 GPUs, 3 types [p9] | Philly contention levels [p9] | Throughput up to 32 % higher [p1] | Small cluster only |
| P08 RLTune | 2025 | RL job priority + MILP allocation, no profiling | order + allocation | Slurm-based cluster [p3] | Philly, Helios, Alibaba [p2] | JCT up to 70 % shorter [p1] | No elasticity or preemption [p8] |

### 5.3 G3 — GPU sharing and placement

| ID | Year | Approach | Decision | Cluster | Trace | Main result | Main gap |
|:--|:--|:--|:--|:--|:--|:--|:--|
| P09 Synergy | 2022 | CPU and memory allocated by job sensitivity | CPU/memory per job | 32 GPUs; sim 512 [p3] | Philly-derived [p2] | Avg JCT up to 1.5× (real), 3.4× (sim) better [p3] | Needs per-job profiling |
| P10 FGD | 2023 | Place partial-GPU tasks to reduce fragmentation | node/GPU placement | emulated 6,200 GPUs [p3] | Alibaba production [p3] | Up to 49 % fewer unallocated GPUs [p2] | Very large cluster only |
| P11 MuxFlow | 2024 | Share GPUs between online inference and training | co-location + SM share | 1,000-GPU testbed [p9] | production workloads [p9] | GPU utilisation 26 % → 76 % [p1] | Conservative memory limit [p11] |

### 5.4 G4 — Workload traces

| ID | Year | Trace | Size | Key findings |
|:--|:--|:--|:--|:--|
| F03 Philly | 2019 | Microsoft Philly (public) | — | ~52 % GPU utilisation; ~30 % of jobs fail or are killed [p3] |
| P12 Helios | 2021 | SenseTime Helios, 4 clusters, Apr–Sep 2020 (public) [p2] | 32.6× more jobs than Philly [p4] | Utilisation 65–90 % [p4]; QSSF scheduling with predictions: avg JCT up to 6.5× better [p2] |
| P13 MLaaS | 2022 | Alibaba PAI, July–Aug 2020, 6,742 GPUs (public) [p2] | — | 65 % of tasks recur ≥ 5 times; SJF with predicted durations: completion time over 63 % lower [p3] |

### 5.5 G5 — Simulators
**P14 Blox** builds a modular toolkit in which the same policy code runs in simulation and on a real cluster:
- simulated JCTs are within 6.1 % of real runs on AWS [P14, p2];
- its re-implementation of Pollux is within 2.4 % of the original [P14, p6].

Several papers from other groups also built simulators and reported how close they are to real runs:

| Paper | Simulator vs real |
|:--|:--|
| P02 AFS | avg JCT error 0.5 % (Tiresias-L) and 5.2 % (AFS-P) on a 64-GPU cluster [p20] |
| P05 Mirage | Slurm simulator: makespan difference < 2.5 %, JCT geometric-mean difference ≤ 15 % [p8] |
| P11 MuxFlow | difference < 5 % from the testbed [p9] |
| P14 Blox | JCT within 6.1 % on average [p2] |

## 6. Synthesis

### 6.1 What has been done
- **Policies:** fixed-size, duration-agnostic scheduling (Tiresias, F02) moved to elastic scheduling that changes GPU counts and batch sizes during training (P01, P02, P03), and then to learned policies (P04, P05, P08).
- **Fairness:** fairness moved from static shares (F04) to fairness for jobs that change over time (P06) and across GPU types (P07).
- **Placement:** placement moved from whole GPUs to shared and partial GPUs, which makes fragmentation the main concern (P10, P11).
- **Public traces:** Philly, Helios and Alibaba PAI are public; recent papers evaluate on them (P08 uses all three [p2]).

### 6.2 What works, and under which conditions (reported numbers only)
- **Elastic GPU allocation:** large average-JCT gains when jobs can change size, e.g. 37–50 % [P01, p2] and up to 3.1× [P02, p2]. These require jobs that can be resized during training.
- **Duration prediction:** helps simple policies. SJF with predicted durations cut average completion time by over 63 % on the Alibaba trace [P13, p3], and prediction-based QSSF reached up to 6.5× [P12, p2].
- **Fragmentation-aware placement:** up to 49 % fewer unallocated GPUs [P10, p2].
- **Results are not directly comparable across papers.** Each uses a different trace, cluster size and baseline set (see the tables in §5).

### 6.3 Common gaps (checklist of method §9.3 for G1–G3)
"—" means not captured in our extract; it does not mean "no".

| ID | Durations needed? | Gang + fragmentation together? | Heterogeneous GPUs? | Fairness? | Real trace? | Real cluster (size)? |
|:--|:--|:--|:--|:--|:--|:--|
| P01 | No (learns online) | — | No [p4] | Yes, finish-time fairness [p3] | Yes, Microsoft | Yes (size —) |
| P02 | No, unknown [p3] | — | No, identical [p5] | — | Yes | Yes, 64 GPUs |
| P03 | No [p11] | — | — | — | No, custom | Yes, 64 GPUs |
| P04 | — | — | Server types vary [p9] | — | Partly, Google arrivals | Yes (size —) |
| P05 | — | — | 3 clusters, 3 GPU types | — | Yes, TACC | Simulator validated against production |
| P06 | Predicted [p8] | — | — | Yes | Derived | Yes, 32 GPUs |
| P07 | — | — | Yes | Yes | Contention levels from Philly | Yes, 24 GPUs |
| P08 | Uses submitted metadata [p2] | — | Yes | — | Yes, 3 public traces | Slurm cluster |
| P09 | — | — | — | — | Philly-derived | Yes, 32 GPUs |
| P10 | — | Fragmentation only | — | — | Yes, Alibaba | Emulated |
| P11 | — | — | — | — | Production | Yes, 1,000 GPUs |

Observations from this table and the notes:
- Few papers evaluate gang scheduling and fragmentation together, although both are frequent in real traces [P13, p5; F03, p6].
- Every paper uses its own trace subset and cluster size, so the same policy cannot be compared across papers.
- The smallest real cluster among the core papers has 24 GPUs (P07). Simulators are validated on large or cloud clusters (P02, P05, P11, P14). None of the included papers validates a simulator on a single multi-GPU machine.

## 7. Gaps our simulator will address
The candidate gaps are sized for a course project.

- **Gap 1 — One simulator, one set of public traces, many classic policies.** FIFO, SJF (with oracle and with predicted durations), FIFO + backfilling, LAS (Tiresias-style) and a fair-share policy are run on the same Philly, Helios and Alibaba PAI trace subsets. Metrics: average and 95th-percentile JCT, queueing delay, utilisation, fragmentation and Jain's fairness index.
  - Evidence: the papers use different traces and baselines (§5, §6.2), and comparing schedulers is hard enough that a toolkit was built for it [P14, p1].
- **Gap 2 — Gang scheduling and fragmentation measured together.** The simulator models gang (all-or-nothing) jobs and reports a fragmentation measure in the style of FGD for each policy.
  - Evidence: gang requirements are common [P13, p5]; fragmentation causes most of the queueing delay of large jobs [F03, p6]; FGD measures fragmentation but for GPU-sharing tasks [P10, p2].
- **Gap 3 — Grounding and validating the simulator on a real multi-GPU machine.** Job speeds and placement slowdowns are measured on one lab machine, and the simulator's predicted JCTs are compared with real runs of a small trace, as P02 and P14 did at larger scale (§5.5).
  - Evidence: placement within a node changes speed substantially [F01, p4–p5], and validation in the included papers is done only on large clusters (§6.3).

## 8. Threats to validity
- **Search coverage:** scripted access was blocked for several databases (§3.1). Only the top 200 records were downloaded for S4–S6 (§3.7), so some relevant papers may be missing.
- **Full-text access:** 11 eligible papers could not be downloaded by script, mostly from ACM (§3.7). The selection is therefore biased toward USENIX and arXiv papers.
- **Extraction depth:** notes are based on targeted extraction, not a full reading. Fields marked "Not captured in our extract" must be checked in the PDF before they are used.
- **Versions:** 9 papers were read in their arXiv version (§3.7).
- **Single reviewer:** screening, scoring and grouping were done by one reviewer (an AI assistant). The teammate cross-check is still pending.
- **Scope:** English only; 14 core papers; the time window is 2021–2026, plus 5 foundational papers.

## 9. References
All references are in `references.bib` (20 entries, same IDs as `papers_master.csv`). Their links are verified against Crossref or the USENIX paper pages.

| ID | Reference |
|:--|:--|
| P01 | A. Qiao et al., "Pollux: Co-adaptive Cluster Scheduling for Goodput-Optimized Deep Learning," USENIX OSDI 2021. https://www.usenix.org/conference/osdi21/presentation/qiao |
| P02 | C. Hwang et al., "Elastic Resource Sharing for Distributed Deep Learning," USENIX NSDI 2021. https://www.usenix.org/conference/nsdi21/presentation/hwang |
| P03 | Z. Bian et al., "Online Evolutionary Batch Size Orchestration for Scheduling Deep Learning Workloads in GPU Clusters," SC '21. https://doi.org/10.1145/3458817.3480859 |
| P04 | X. Zhao, C. Wu, "Large-Scale Machine Learning Cluster Scheduling via Multi-Agent Graph Reinforcement Learning," IEEE TNSM, vol. 19, 2022. https://doi.org/10.1109/tnsm.2021.3139607 |
| P05 | Q. Ding et al., "Mirage: Towards Low-interruption Services on Batch GPU Clusters with Reinforcement Learning," SC '23. https://doi.org/10.1145/3581784.3607042 |
| P06 | P. Zheng et al., "Shockwave: Fair and Efficient Cluster Scheduling for Dynamic Adaptation in Machine Learning," USENIX NSDI 2023. https://www.usenix.org/conference/nsdi23/presentation/zheng |
| P07 | Z. Mo, H. Xu, W. C. Lau, "Optimal Resource Efficiency with Fairness in Heterogeneous GPU Clusters," Middleware '24. https://doi.org/10.1145/3652892.3654792 |
| P08 | S. Dongare et al., "Hybrid Learning and Optimization-Based Dynamic Scheduling for DL Workloads on Heterogeneous GPU Clusters," SoCC '25. https://doi.org/10.1145/3772052.3772257 |
| P09 | J. Mohan et al., "Looking Beyond GPUs for DNN Scheduling on Multi-Tenant Clusters," USENIX OSDI 2022. https://www.usenix.org/conference/osdi22/presentation/mohan |
| P10 | Q. Weng et al., "Beware of Fragmentation: Scheduling GPU-Sharing Workloads with Fragmentation Gradient Descent," USENIX ATC 2023. https://www.usenix.org/conference/atc23/presentation/weng |
| P11 | X. Liu et al., "MuxFlow: efficient GPU sharing in production-level clusters with more than 10000 GPUs," Sci. China Inf. Sci., vol. 67, 2024. https://doi.org/10.1007/s11432-024-4227-2 |
| P12 | Q. Hu et al., "Characterization and Prediction of Deep Learning Workloads in Large-Scale GPU Datacenters," SC '21. https://doi.org/10.1145/3458817.3476223 |
| P13 | Q. Weng et al., "MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters," USENIX NSDI 2022. https://www.usenix.org/conference/nsdi22/presentation/weng |
| P14 | S. Agarwal, A. Phanishayee, S. Venkataraman, "Blox: A Modular Toolkit for Deep Learning Schedulers," EuroSys '24. https://doi.org/10.1145/3627703.3629583 |
| F01 | W. Xiao et al., "Gandiva: Introspective Cluster Scheduling for Deep Learning," USENIX OSDI 2018. https://www.usenix.org/conference/osdi18/presentation/xiao |
| F02 | J. Gu et al., "Tiresias: A GPU Cluster Manager for Distributed Deep Learning," USENIX NSDI 2019. https://www.usenix.org/conference/nsdi19/presentation/gu |
| F03 | M. Jeon et al., "Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads," USENIX ATC 2019. https://www.usenix.org/conference/atc19/presentation/jeon |
| F04 | K. Mahajan et al., "Themis: Fair and Efficient GPU Cluster Scheduling," USENIX NSDI 2020. https://www.usenix.org/conference/nsdi20/presentation/mahajan |
| F05 | D. Narayanan et al., "Heterogeneity-Aware Cluster Scheduling Policies for Deep Learning Workloads," USENIX OSDI 2020. https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak |
| S01 | Z. Ye et al., "Deep Learning Workload Scheduling in GPU Datacenters: A Survey," ACM Computing Surveys, vol. 56, 2024. https://doi.org/10.1145/3638757 |
