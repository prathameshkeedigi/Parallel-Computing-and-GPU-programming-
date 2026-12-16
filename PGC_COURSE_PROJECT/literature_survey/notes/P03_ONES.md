# P03 — ONES

**Full citation:** Z. Bian, S. Li, W. Wang, Y. You, "Online Evolutionary Batch Size Orchestration for Scheduling Deep Learning Workloads in GPU Clusters," Proc. International Conference for High Performance Computing, Networking, Storage and Analysis (SC '21), pp. 1–15, 2021.
**DOI / link:** https://doi.org/10.1145/3458817.3480859
**Full text read:** arXiv 2108.03645 (author version) → converted to `markdown_papers/G1_scheduling_policies/P03.md`
**Type:** Conference (SC 2021)     **Group:** G1 (Adaptive (evolutionary batch-size search))
**How found:** Database search (arXiv S1, OpenAlex S1)
**Quality score:** 5.5 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=0.5)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
Existing GPU schedulers rely on static policies and lack elasticity, so they cannot reach optimal efficiency. [Abstract, p1]

## 2. Approach (the core idea)
ONES manages the elasticity of each job through its training batch size and chooses the batch size with an online evolutionary search that keeps improving the scheduling decisions. [Abstract, p1]

## 3. Methodology
- Decision: batch size, and hence GPUs, per job
- Policy type: heuristic search (online evolutionary algorithm) [p4]
- Job model: elastic; job lengths assumed hard to know in advance (as in Tiresias) [p11]
- Cluster model: 16 GPU servers of TACC Longhorn, 64 GPUs, InfiniBand [p8]
- Objective: average JCT
- Workload: custom traces built from typical DL tasks used in prior work (50 workloads) [p8]
- Evaluation: real testbed
- Baselines: a DRL scheduler, Tiresias, Optimus [p8]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Average JCT | 26.9 %, 45.6 % and 41.7 % lower | DRL, Tiresias, Optimus | p9 |
| Average JCT vs cluster size | improvement grows from 19 %/44 %/24 % (16 GPUs) to 27 %/46 %/42 % (64 GPUs) | DRL / Tiresias / Optimus | p11 |

## 5. Gap
- **Gap stated by the authors:** Not stated in our extract (no limitations section found).
- **Gap we observe (our reasoning):** The workload is a custom trace, not a public production trace, and the test stops at 64 GPUs.

## 6. Relevance to our simulator
Shows elastic batch-size scheduling on a real 64-GPU testbed; baselines Tiresias and Optimus.
