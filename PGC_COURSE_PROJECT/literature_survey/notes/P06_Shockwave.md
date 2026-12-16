# P06 — Shockwave

**Full citation:** P. Zheng, R. Pan, T. Khan, S. Venkataraman, A. Akella, "Shockwave: Fair and Efficient Cluster Scheduling for Dynamic Adaptation in Machine Learning," 20th USENIX Symposium on Networked Systems Design and Implementation (NSDI 23), 2023.
**DOI / link:** https://www.usenix.org/conference/nsdi23/presentation/zheng
**Full text read:** USENIX open-access PDF → converted to `markdown_papers/G2_fairness_heterogeneity/P06.md`
**Type:** Conference (USENIX NSDI 2023)     **Group:** G2 (Fairness under dynamic adaptation)
**How found:** Backward snowballing (cited by P08)
**Quality score:** 6 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=1)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
Fair schedulers based on economic theory (DRF, Themis, REF) assume that jobs have known, static resource requests. Jobs that adapt during training (e.g. batch-size scaling) change their needs in ways not known in advance. [p2]

## 2. Approach (the core idea)
Shockwave extends market theory from static to dynamic settings and predicts each job's future adaptation (Bayesian updating of its trajectory), then schedules in rounds to optimise efficiency and long-term fairness together. [Abstract p2; §2, p3; p8]

## 3. Methodology
- Decision: GPUs given to each job in each round
- Policy type: optimisation (solver) with prediction
- Job model: jobs with dynamic adaptation; linear slowdown assumed when given fewer GPUs than requested [p4]
- Cluster model: 32-GPU testbed; simulated 256 GPUs with 900 active jobs [p3]
- Objective: makespan and fairness
- Workload: traces derived from prior real-world systems [p3]
- Evaluation: testbed and trace-driven simulation [p2]
- Baselines: Themis, Gavel, AlloX and other fair schedulers [p3]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Makespan | 1.3× better | existing fair schedulers | p2 (Abstract), p3 |
| Fairness | 2× better | existing fair schedulers | p2, p3 |
| At scale (256 GPUs) | makespan 1.26–1.37×, fairness 2.5–3.1× better | existing schedulers | p3 |
| Solver overhead | < 12.5 % of a two-minute round | — | p3 |

## 5. Gap
- **Gap stated by the authors:** "As in Themis, we assume a linear slowdown when the number of allocated GPUs is less than requested" [p4].
- **Gap we observe (our reasoning):** Benefits depend on jobs that adapt during training; for fixed-size jobs the advantage is not shown in our extract.

## 6. Relevance to our simulator
Fairness metrics and round-based scheduling. Code: https://github.com/uw-mad-dash/shockwave [p3].
