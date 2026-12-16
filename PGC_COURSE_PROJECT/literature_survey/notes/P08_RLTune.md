# P08 — RLTune

**Full citation:** S. Dongare, R. I. S. Khan, H. Albahar, N. Zhao, D. Meléndez-Maita, A. R. Butt, "Hybrid Learning and Optimization-Based Dynamic Scheduling for DL Workloads on Heterogeneous GPU Clusters," Proc. 2025 ACM Symposium on Cloud Computing (SoCC '25), pp. 557–570, 2025.
**DOI / link:** https://doi.org/10.1145/3772052.3772257
**Full text read:** arXiv 2512.10271 (author version) → converted to `markdown_papers/G2_fairness_heterogeneity/P08.md`
**Type:** Conference (ACM SoCC 2025)     **Group:** G2 (Heterogeneity-aware, learning-based)
**How found:** Database search (arXiv S1/S3, OpenAlex S1/S3)
**Quality score:** 6 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=1)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
GPU clusters are increasingly heterogeneous, and cloud platforms have little visibility into application characteristics, so per-job profiling is often infeasible. [Abstract p1; p1–2]

## 2. Approach (the core idea)
RLTune is application-agnostic: an RL agent prioritises jobs using only user-submitted metadata and queue information, and a Mixed-Integer Linear Program (GLPK solver in CVXPY) allocates the resources. [p2, p7]

## 3. Methodology
- Decision: job order (priority) and GPU allocation
- Policy type: hybrid (RL + MILP) [p7]
- Job model: no elastic resizing and no preemption in the evaluation [p8]
- Cluster model: heterogeneous clusters; controlled experiments on a Slurm-based cluster [p3]
- Objective: wait time, JCT, bounded slowdown (BSLD), utilisation [p2]
- Workload: public traces Philly, Helios and Alibaba PAI; 90 % for training, 10 % held out [p2, p5]
- Evaluation: trace-driven simulation and Slurm cluster experiments
- Baselines: FCFS/FIFO, SJF, F1, WFP3, Slurm multifactor priority [p8, p11]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| GPU utilisation | up to 20 % higher | baseline policies | p1 (Abstract) |
| Queueing delay | up to 81 % lower | baseline policies | p1 |
| JCT | up to 70 % shorter | baseline policies | p1 |
| BSLD | 71.54 % (Philly) and 81.18 % (Helios) lower | Slurm multifactor (simulation) | p11 |
| Utilisation | 13.62 % (Philly) and 19.71 % (Helios) higher | F1 and SJF | p10 |

## 5. Gap
- **Gap stated by the authors:** "Evaluation does not support elastic resource modification (GPU type or count) or preemption within the scope of this work" [p8].
- **Gap we observe (our reasoning):** The RL policy must be trained per trace and policy; cross-policy transfer is weaker in some cases (negative values in Table 7, p10).

## 6. Relevance to our simulator
Uses the same three public traces our simulator can use, and compares directly with Slurm. Code: https://github.com/dshruti20/RLTune [found in paper].
