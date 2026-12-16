# P04 — MARL + GNN scheduler

**Full citation:** X. Zhao, C. Wu, "Large-Scale Machine Learning Cluster Scheduling via Multi-Agent Graph Reinforcement Learning," IEEE Transactions on Network and Service Management, vol. 19, pp. 4962–4974, 2022.
**DOI / link:** https://doi.org/10.1109/tnsm.2021.3139607
**Full text read:** arXiv 2112.13354 (author version) → converted to `markdown_papers/G1_scheduling_policies/P04.md`
**Type:** Journal (IEEE TNSM, vol. 19, 2022)     **Group:** G1 (Learning-based (multi-agent RL) with placement)
**How found:** Database search (arXiv S1/S4, OpenAlex S1)
**Quality score:** 4.5 / 6  (Q1=1, Q2=1, Q3=0.5, Q4=1, Q5=1, Q6=0)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
Sharing servers among jobs raises utilisation but causes interference between co-located DL jobs. In clusters with thousands of GPU servers, a single RL scheduler is slow to train and may not converge. [Abstract and §1, p1]

## 2. Approach (the core idea)
Several RL scheduler agents, using graph neural networks and an interference model, learn fine-grained placement of each worker/parameter server onto GPU groups (GPUs attached to the same CPU). [p1–2, p6]

## 3. Methodology
- Decision: placement of workers and parameter servers on GPU groups [p2]
- Policy type: learning-based (multi-agent RL + GNN), trained offline in simulation [p6]
- Job model: parameter-server training jobs; time divided into scheduling intervals [p6]
- Cluster model: several server architectures and topologies (incl. VL2, BCube) [p9]
- Objective: average JCT
- Workload: job arrival pattern from Google cluster traces, down-scaled [p8]
- Evaluation: testbed and trace-driven simulation [p1]
- Baselines: Tetris and other representative schemes [p8]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Average JCT | more than 20 % better | representative scheduling schemes | p1 (Abstract) |
| Average JCT | at least 24.3 % better | all baselines | p9 |
| Average JCT across server architectures | at least 22 % better | baselines | p9 |
| Interference model prediction error | 13.1 % (vs 24.6 % linear, 22.9 % quadratic) | TRACON models | p10 (Table III) |

## 5. Gap
- **Gap stated by the authors:** Not stated in our extract (no limitations section found).
- **Gap we observe (our reasoning):** Arrivals come from Google traces, which are not DL-job traces, and the arrival rate is down-scaled; the job model is parameter-server only.

## 6. Relevance to our simulator
Example of learning-based placement; its motivation experiments report 30 % (p2) and 37 % (p3) average training slowdowns, which show why placement matters.
