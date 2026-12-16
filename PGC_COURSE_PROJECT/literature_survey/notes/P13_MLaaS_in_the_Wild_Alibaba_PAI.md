# P13 — MLaaS in the Wild (Alibaba PAI)

**Full citation:** Q. Weng, W. Xiao, Y. Yu, W. Wang, C. Wang, J. He, Y. Li, L. Zhang, W. Lin, Y. Ding, "MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters," 19th USENIX Symposium on Networked Systems Design and Implementation (NSDI 22), 2022.
**DOI / link:** https://www.usenix.org/conference/nsdi22/presentation/weng
**Full text read:** USENIX open-access PDF → converted to `markdown_papers/G4_workload_traces/P13.md`
**Type:** Conference (USENIX NSDI 2022)     **Group:** G4 (Trace analysis)
**How found:** Backward snowballing (cited by S01, P07, P08, P10, P11, P14)
**Quality score:** 5 / 6  (Q1=1, Q2=0.5, Q3=1, Q4=0.5, Q5=1, Q6=1)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
Large ML-as-a-Service clusters with heterogeneous GPUs run very diverse workloads, which makes high utilisation hard to achieve. [Abstract, p2]

## 2. Approach (the core idea)
A characterisation of a two-month trace (July–August 2020) from an Alibaba PAI production cluster with 6,742 GPUs, released publicly, with trace-driven studies of scheduling policies. [p2]

## 3. Methodology
- Decision (studied policies): job order (SJF with predicted durations), reserving-and-packing placement [p3]
- Cluster model: 6,742 heterogeneous GPUs [p2]
- Objective: completion time, queueing delay
- Workload: Alibaba PAI trace (2020) [p2]
- Evaluation: trace analysis + trace-driven simulation [p3]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Average completion time | over 63 % lower with SJF using predicted durations | — | p3 |
| Queueing delay | 68 % lower for high-GPU tasks, 45 % for all (reserving-and-packing) | — | p3 |
| Recurring tasks | 65 % of tasks run at least 5 times; most recurring durations predicted within 25 % error | — | p3 |
| Gang scheduling | about 85 % of task instances need gang scheduling; 20 % on more than 100 GPUs | — | p5 |
| User skew | about 77 % of instances from the top 5 % of users | — | p5 |

## 5. Gap
- **Gap stated by the authors:** Application semantics (training vs inference, framework) are not available, because the cluster scheduler only sees containers [p4].
- **Gap we observe (our reasoning):** Scheduling results are from simulation on the trace; no live comparison with other schedulers.

## 6. Relevance to our simulator
Public trace (part of https://github.com/alibaba/clusterdata, p2) with GPU-type, gang and duration information for our simulator.
