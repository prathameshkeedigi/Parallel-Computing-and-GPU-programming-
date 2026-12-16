# P05 — Mirage

**Full citation:** Q. Ding, P. Zheng, S. Kudari, S. Venkataraman, Z. Zhang, "Mirage: Towards Low-interruption Services on Batch GPU Clusters with Reinforcement Learning," Proc. International Conference for High Performance Computing, Networking, Storage and Analysis (SC '23), pp. 1–13, 2023.
**DOI / link:** https://doi.org/10.1145/3581784.3607042
**Full text read:** arXiv 2306.14086 (author version) → converted to `markdown_papers/G1_scheduling_policies/P05.md`
**Type:** Conference (SC 2023)     **Group:** G1 (Learning-based provisioning on a Slurm batch GPU cluster)
**How found:** Database search (arXiv S1, OpenAlex S1)
**Quality score:** 6 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=1)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
On GPU clusters run by traditional batch schedulers such as Slurm, fixed wall-clock limits force DL users to run chains of batch jobs, and long queue waits cause interruptions between them. [Abstract, p1]

## 2. Approach (the core idea)
Mirage is a proactive job provisioner that learns how the queue state changes from historical traces, using statistical learning and RL (random forest, XGBoost, Deep Q-Network, policy gradient), and is trained against a low-overhead Slurm simulator. [p1–2]

## 3. Methodology
- Decision: when to submit the next job of a chain
- Policy type: learning-based (DQN, policy gradient; transformer and MoE predictors) [p1, p9]
- Job model: Slurm batch jobs with wall-clock limits
- Cluster model: TACC Longhorn (88 nodes, V100), Frontera (84 nodes, RTX), Lonestar6 (76 nodes, A100) [p2]
- Objective: interruption time and the share of jobs with zero interruption
- Workload: 20-month traces (Longhorn, Frontera) and a 5-month trace (Lonestar6), split 80:20 for training/validation [p2]
- Evaluation: Slurm simulator, validated against production [p2, p8]
- Baselines: two heuristic strategies; random forest and XGBoost [p2, p9]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Interruption | 17–100 % lower; 23–76 % of jobs with zero interruption | reactive submission | p1 (Abstract) |
| Average interruption (heavy load) | 25–53 %, 21–44 %, 77–100 % lower on the three traces | two heuristic strategies | p2 |
| Simulator fidelity | makespan difference < 2.5 %; JCT geometric-mean difference ≤ 15 % | real runs | p8 |
| Simulator overhead | 3–26× lower | standard Slurm simulator | p8 |

## 5. Gap
- **Gap stated by the authors:** The learned methods "are trained with a cluster job trace, and they are only effective on that cluster" [p2].
- **Gap we observe (our reasoning):** Targets interruption of chained jobs, not JCT of a job mix; each cluster needs its own trained model.

## 6. Relevance to our simulator
Directly relevant to the lab setting: GPU clusters scheduled by Slurm, with a Slurm simulator. Code: https://github.com/zhaozhang/Mirage [found in paper].
