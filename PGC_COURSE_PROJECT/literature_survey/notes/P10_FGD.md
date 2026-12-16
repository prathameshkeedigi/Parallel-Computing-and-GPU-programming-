# P10 — FGD

**Full citation:** Q. Weng, L. Yang, Y. Yu, W. Wang, X. Tang, G. Yang, L. Zhang, "Beware of Fragmentation: Scheduling GPU-Sharing Workloads with Fragmentation Gradient Descent," 2023 USENIX Annual Technical Conference (USENIX ATC 23), 2023.
**DOI / link:** https://www.usenix.org/conference/atc23/presentation/weng
**Full text read:** USENIX open-access PDF → converted to `markdown_papers/G3_sharing_placement/P10.md`
**Type:** Conference (USENIX ATC 2023)     **Group:** G3 (GPU sharing and fragmentation)
**How found:** Backward snowballing (cited by P08)
**Quality score:** 6 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=1)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
GPU sharing lets tasks use partial GPUs, but in large clusters it causes fragmentation: 21–42 % of unallocated GPU resources become fragments that the current workload cannot use. [Abstract p2; p3]

## 2. Approach (the core idea)
The paper defines a statistical measure of fragmentation and schedules each task to the node that reduces the expected fragmentation most (Fragmentation Gradient Descent, FGD). [Abstract, p2]

## 3. Methodology
- Decision: which node/GPU a (partial-GPU) task is placed on
- Policy type: heuristic (gradient of a fragmentation measure)
- Job model: tasks requesting partial or whole GPUs; minimum unit 0.01 GPU [p4]
- Cluster model: emulated cluster of more than 1,200 nodes and 6,200 GPUs [p3]
- Objective: unallocated (fragmented) GPUs
- Workload: Alibaba production traces and synthesised traces [p3]
- Evaluation: Kubernetes scheduler implementation + emulator [p3]
- Baselines: packing-based schedulers [p2]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Unallocated GPUs | up to 49 % fewer (290 more GPUs used) | packing-based schedulers | p2 (Abstract), p3 |
| Fragmentation in production | 21–42 % of unallocated GPU resources are fragments | — | p3 |
| Allocation ceiling | GPU allocation rate can reach 85–90 % maximum | — | p4 |

## 5. Gap
- **Gap stated by the authors:** Not stated in our extract.
- **Gap we observe (our reasoning):** Evaluated on an emulator of a very large cluster; behaviour on a few-node cluster is not shown.

## 6. Relevance to our simulator
Gives a usable fragmentation metric for our simulator; its simulator is Kubernetes-based. Code and data: https://github.com/hkust-adsl/kubernetes-scheduler-simulator and https://github.com/alibaba/clusterdata [p3].
