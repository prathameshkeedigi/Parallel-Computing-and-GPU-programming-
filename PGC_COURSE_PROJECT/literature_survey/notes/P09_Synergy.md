# P09 — Synergy

**Full citation:** J. Mohan, A. Phanishayee, J. Kulkarni, V. Chidambaram, "Looking Beyond GPUs for DNN Scheduling on Multi-Tenant Clusters," 16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22), 2022. (Preprint title: "Synergy: Resource Sensitive DNN Scheduling in Multi-Tenant Clusters".)
**DOI / link:** https://www.usenix.org/conference/osdi22/presentation/mohan
**Full text read:** USENIX open-access PDF → converted to `markdown_papers/G3_sharing_placement/P09.md`
**Type:** Conference (USENIX OSDI 2022)     **Group:** G3 (Placement of CPU/memory with GPUs)
**How found:** Database search (arXiv/OpenAlex S1, under the preprint title)
**Quality score:** 6 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=1)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
Existing schedulers treat the GPU as the dominant resource and give CPU and memory in proportion to the GPUs requested, although DNN jobs differ widely in how much CPU and memory they need. [Abstract, p2]

## 2. Approach (the core idea)
Synergy profiles each job's sensitivity to CPU and memory cheaply (optimistic profiling) and allocates them disproportionately. Synergy-OPT (a linear program) gives an upper bound, and Synergy-TUNE is a fast near-optimal heuristic. [p3]

## 3. Methodology
- Decision: CPU and memory given with the GPUs of each job
- Policy type: optimisation (LP) + heuristic; works under several scheduling policies [p5]
- Job model: rigid GPU demand; CPU/memory flexible
- Cluster model: physical 32-GPU cluster; simulated up to 512 GPUs [p3]
- Objective: average JCT, makespan, 99th-percentile JCT
- Workload: Philly-derived trace with varied load [p2]
- Evaluation: prototype + event-driven simulator written in Python [p3]
- Baselines: GPU-proportional allocation [p2]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Average JCT | up to 1.5× better (physical 32 GPUs) | GPU-proportional | p3 |
| Average JCT | up to 3.4× better (simulated 512 GPUs) | GPU-proportional | p2, p3 |
| Synergy-TUNE quality | within 10 % of Synergy-OPT | LP optimum | p3 |
| Profiling time | up to 30× lower | full profiling | p3 |
| CPU sensitivity example | AlexNet 3.1× faster when CPU:GPU ratio goes from 3 to 12 | — | p4 |

## 5. Gap
- **Gap stated by the authors:** Not stated in our extract.
- **Gap we observe (our reasoning):** GPU types are not the focus; the policy depends on profiling each job before scheduling.

## 6. Relevance to our simulator
Its event-driven Python simulator is the model closest to our planned simulator. Code: https://github.com/msr-fiddle/synergy [found in paper].
