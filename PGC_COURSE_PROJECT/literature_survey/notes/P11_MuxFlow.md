# P11 — MuxFlow

**Full citation:** X. Liu, Y. Zhao, S. Liu, X. Li, Y. Zhu, X. Liu, X. Jin, "MuxFlow: efficient GPU sharing in production-level clusters with more than 10000 GPUs," Science China Information Sciences, vol. 67, 2024. (Read: arXiv 2303.13803, "MuxFlow: Efficient and Safe GPU Sharing in Large-Scale Production Deep Learning Clusters".)
**DOI / link:** https://doi.org/10.1007/s11432-024-4227-2
**Full text read:** arXiv 2303.13803 (preprint; title differs from the journal version) → converted to `markdown_papers/G3_sharing_placement/P11.md`
**Type:** Journal (Science China Information Sciences, vol. 67, 2024); read as arXiv preprint     **Group:** G3 (GPU sharing (online + offline))
**How found:** Database search (arXiv S1, OpenAlex S1/S4)
**Quality score:** 5.5 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=0.5)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
Most methods give a whole GPU to a single workload, so GPUs are under-used: in the studied cluster both GPU and SM utilisation are below 60 % for more than 99 % of GPUs. [p1, p3]

## 2. Approach (the core idea)
MuxFlow lets latency-critical online inference and offline training share GPUs, with safety mechanisms (error handling, dynamic SM allocation) and a matching step that pairs workloads. [p2, p6–p8]

## 3. Methodology
- Decision: which offline workload shares which GPU, and its SM share
- Policy type: heuristic with empirically chosen parameters [p9]
- Job model: online (latency-critical) + offline (training) workloads
- Cluster model: testbed of 125 machines and 1,000 GPUs; production deployment [p9]
- Objective: GPU utilisation without hurting online workloads
- Workload: actual online workloads and real-time requests of the company [p9]
- Evaluation: testbed, simulator (< 5 % difference from testbed), production [p9]
- Baselines: Not captured in our extract

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| GPU utilisation | 26 % → 76 % | before deployment | p1, p2 |
| SM activity | 16 % → 33 % | before deployment | p1, p2 |
| GPU memory use | 42 % → 48 % | before deployment | p1, p2 |
| Simulator fidelity | < 5 % difference | testbed | p9 |

## 5. Gap
- **Gap stated by the authors:** GPU memory use rose less than other measures "because of our conservative memory limitation for offline workloads" [p11].
- **Gap we observe (our reasoning):** Numbers are from the arXiv version; the journal version may differ. Production-specific (ByteDance); no public code found.

## 6. Relevance to our simulator
Shows GPU sharing (NVIDIA MPS) as a real production technique; useful as an optional sharing feature in our simulator.
