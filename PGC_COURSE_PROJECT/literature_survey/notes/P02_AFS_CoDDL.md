# P02 — AFS / CoDDL

**Full citation:** C. Hwang, T. Kim, S. Kim, J. Shin, K. Park, "Elastic Resource Sharing for Distributed Deep Learning," 18th USENIX Symposium on Networked Systems Design and Implementation (NSDI 21), 2021.
**DOI / link:** https://www.usenix.org/conference/nsdi21/presentation/hwang
**Full text read:** USENIX open-access PDF → converted to `markdown_papers/G1_scheduling_policies/P02.md`
**Type:** Conference (USENIX NSDI 2021)     **Group:** G1 (Elastic sharing vs SRTF / LAS)
**How found:** Backward snowballing (cited by S01, P06, P07, P09, P11, P12, P14)
**Quality score:** 5.5 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=0.5)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
Traditional algorithms such as Shortest-Remaining-Time-First (SRTF) perform poorly for deep learning training jobs: prioritising only short jobs is sub-optimal, and job-level preemption is too coarse to reduce head-of-line blocking. [Abstract, p2]

## 2. Approach (the core idea)
Apathetic Future Share (AFS) balances resource efficiency against short-job priority and avoids over-optimistic assumptions about future free resources. CoDDL, a system framework, automatically parallelises jobs and re-adjusts their GPU shares frequently. [Abstract, p2]

## 3. Methodology
- Decision: number of GPUs allocated to each job after every arrival or completion event [p5]
- Policy type: heuristic (AFS-L, AFS-P variants)
- Job model: elastic; arrivals and training durations not known in advance [p3]
- Cluster model: all GPUs assumed identical [p5]; real 64-GPU cluster for validation [p20]
- Objective: average JCT
- Workload: real-world DLT traces (11 traces listed in an appendix table) [p4]; Philly traces are cited [ref 5]
- Evaluation: real cluster runs (down-scaled traces) and a simulator [p11, p20]
- Baselines: Themis, SRTF, SRSF, Tiresias-L, Optimus, Max-Min [p2, p4, p11]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Average JCT | up to 2.2×, 2.7× and 3.1× better | Themis, SRTF, Tiresias-L | p2 (Abstract) |
| Average JCT (testbed, traces a/b) | 3.54× / 2.93× better | Tiresias-L | p11 |
| Average JCT (testbed, traces a/b) | 1.12× / 1.66× better | Optimus | p11 |
| Average JCT (testbed, traces a/b) | 1.22× / 1.30× better | Themis | p11 |
| Simulator fidelity | avg JCT sim 5.62 h vs real 5.65 h (0.5 % error, Tiresias-L); 1.83 h vs 1.93 h (5.2 % error, AFS-P) | real 64-GPU runs | p20 (Fig. 15) |

## 5. Gap
- **Gap stated by the authors:** AFS assumes the future will be similar to the past [p3] and that all GPUs are identical [p5].
- **Gap we observe (our reasoning):** AFS-P performs 6.3× more reconfigurations on average (up to 22×) than Tiresias-L on real traces [p8]; the cost of so many reconfigurations on a small cluster is not clear from our reading.

## 6. Relevance to our simulator
SRTF, SRSF and Tiresias-L as baselines; its simulator-vs-real validation method is a model for validating our simulator.
