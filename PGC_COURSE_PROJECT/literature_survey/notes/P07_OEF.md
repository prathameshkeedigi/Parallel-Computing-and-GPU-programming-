# P07 — OEF

**Full citation:** Z. Mo, H. Xu, W. C. Lau, "Optimal Resource Efficiency with Fairness in Heterogeneous GPU Clusters," Proc. 25th International Middleware Conference, pp. 36–48, 2024.
**DOI / link:** https://doi.org/10.1145/3652892.3654792
**Full text read:** arXiv 2403.18545 (author version) → converted to `markdown_papers/G2_fairness_heterogeneity/P07.md`
**Type:** Conference (ACM Middleware 2024)     **Group:** G2 (Fairness + heterogeneity)
**How found:** Database search (arXiv S1/S3, OpenAlex S1/S3)
**Quality score:** 5.5 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=0.5)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
In clusters with several GPU types, jobs speed up differently on each type. Fairness properties conflict with each other, and a user can gain by lying about speedups, which lowers overall efficiency (an 8 % drop in the paper's example). [§2.3, p3; p5]

## 2. Approach (the core idea)
OEF is an allocation framework with a non-cooperative (strategy-proof) mode and a cooperative mode, plus a placer that reduces network contention. [Abstract p1; p10]

## 3. Methodology
- Decision: GPU-type allocation per user, then placement
- Policy type: optimisation
- Job model: multi-tenant; round-robin within each tenant [p10]
- Cluster model: 24 GPUs: 8 × RTX 3070, 8 × RTX 3080, 8 × RTX 3090, four of the same type per host [p9]
- Objective: training throughput, JCT, fairness properties
- Workload: contention levels kept consistent with Microsoft's Philly trace [p9]
- Evaluation: real cluster, including a three-day run [p11]
- Baselines: Gandiva-fair and other heterogeneity-aware schedulers [p9]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Overall training throughput | up to 32 % higher | heterogeneity-aware schedulers | p1 (Abstract), p2 |
| Overall JCT (long term) | up to 19 % lower | baselines | p2 |
| Placer (network contention) | additional 1.24× throughput | OEF without placer | p10 |

## 5. Gap
- **Gap stated by the authors:** Not stated in our extract.
- **Gap we observe (our reasoning):** Tested on a 24-GPU cluster only; no public code link found in the paper text.

## 6. Relevance to our simulator
Its testbed (24 consumer GPUs of three types) is close in scale to a university lab; shows how to measure fairness with heterogeneous GPUs.
