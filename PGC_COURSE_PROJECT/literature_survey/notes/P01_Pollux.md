# P01 — Pollux

**Full citation:** A. Qiao, S. K. Choe, S. J. Subramanya, W. Neiswanger, Q. Ho, H. Zhang, G. R. Ganger, E. P. Xing, "Pollux: Co-adaptive Cluster Scheduling for Goodput-Optimized Deep Learning," 15th USENIX Symposium on Operating Systems Design and Implementation (OSDI 21), 2021.
**DOI / link:** https://www.usenix.org/conference/osdi21/presentation/qiao
**Full text read:** USENIX open-access PDF → converted to `markdown_papers/G1_scheduling_policies/P01.md`
**Type:** Conference (USENIX OSDI 2021)     **Group:** G1 (Adaptive / elastic resource scaling)
**How found:** Backward snowballing (cited by S01, P06, P08, P09, P10, P11, P12, P14)
**Quality score:** 6 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=1)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
Most schedulers expect users to fix the number of resources for each job, which often wastes resources. Schedulers that choose resources for users do not consider that the training itself (e.g. batch size) can be re-tuned to use the given resources better. [Abstract, p2]

## 2. Approach (the core idea)
Pollux defines goodput, which combines system throughput with statistical efficiency, and models how each job's goodput changes when resources are added or removed. A per-job agent (PolluxAgent) tunes the job, and a cluster scheduler (PolluxSched) re-assigns resources to maximise cluster-wide goodput while respecting fairness. [Abstract p2; §4.1–4.2, p9]

## 3. Methodology
- Decision: number of GPUs per job and the job's batch size; resources are re-assigned during training [p2, p9]
- Policy type: model-based optimisation of goodput
- Job model: elastic (re-allocated while running); durations not required in advance
- Cluster model: real GPU testbed (size not captured in our extract) plus simulator [p10]
- Objective: average JCT and finish-time fairness [p3]
- Workload: 160 jobs sampled from the busiest 8-hour range (hours 3–10) of the Microsoft deep learning cluster traces [p11]
- Evaluation: testbed experiments and a cluster simulator [p10]
- Baselines: Tiresias and Optimus [p3]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Average JCT | 37–50 % lower, even when baselines get well-tuned job configurations | state-of-the-art DL schedulers | p2 (Abstract), p10 |
| Average JCT | up to 73 % lower | Tiresias, Optimus | p3 |
| Finish-time fairness | 1.5–5.4× better | baseline DL schedulers | p3, p10 |
| Cloud training cost | potentially 25 % lower with goodput-driven auto-scaling | — | p3 |

## 5. Gap
- **Gap stated by the authors:** "Pollux's current throughput model does not consider accelerator heterogeneity" [footnote, p4]. The linear assumptions of its throughput model "may diverge from reality for specialized hardware" and other parallelisation strategies [p8].
- **Gap we observe (our reasoning):** Pollux needs its agent library inside the training code (PolluxAgent is a Python library imported into DL training code, p10), so it cannot schedule unmodified jobs.

## 6. Relevance to our simulator
Goodput idea, and its way of sampling jobs from the Microsoft (Philly) trace. Code: https://github.com/petuum/adaptdl [p2].
