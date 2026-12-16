# P12 — Helios

**Full citation:** Q. Hu, P. Sun, S. Yan, Y. Wen, T. Zhang, "Characterization and Prediction of Deep Learning Workloads in Large-Scale GPU Datacenters," Proc. International Conference for High Performance Computing, Networking, Storage and Analysis (SC '21), pp. 1–15, 2021.
**DOI / link:** https://doi.org/10.1145/3458817.3476223
**Full text read:** arXiv 2109.01313 (author version) → converted to `markdown_papers/G4_workload_traces/P12.md`
**Type:** Conference (SC 2021)     **Group:** G4 (Trace analysis + duration prediction)
**How found:** Database search (arXiv S1, OpenAlex S1)
**Quality score:** 5.5 / 6  (Q1=1, Q2=1, Q3=1, Q4=0.5, Q5=1, Q6=1)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
Optimising GPU datacenter scheduling needs an understanding of real workloads, but the Philly trace was the only public DL workload dataset and dates from 2017. [p2]

## 2. Approach (the core idea)
The paper analyses job traces from four clusters of SenseTime's Helios datacenter (April–September 2020) and builds a prediction-based framework with two services: Quasi-Shortest-Service-First (QSSF) scheduling and Cluster Energy Saving. [Abstract p1; p2]

## 3. Methodology
- Decision (QSSF service): job order by predicted service priority
- Policy type: prediction-based priority scheduling
- Cluster model: four clusters; one (Saturn) mixes Pascal and Volta GPUs [p2]
- Objective: JCT, queueing delay, utilisation
- Workload: Helios traces (released publicly) [p2]
- Evaluation: trace-driven simulation
- Baselines: Not captured in our extract

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Average JCT (QSSF) | up to 6.5× better | — | p1 (Abstract), p2 |
| Queueing delay (QSSF) | up to 20.2× lower | — | p2 |
| Node utilisation (energy service) | up to 13 % higher | — | p1, p2 |
| Trace size | Helios has 32.6× more jobs than Philly | Philly | p4 |
| GPU time wasted on failed jobs | over one-third (Philly) vs 9.3 % (Helios) | — | p4 |

## 5. Gap
- **Gap stated by the authors:** Not stated in our extract.
- **Gap we observe (our reasoning):** The baseline for the 6.5× figure was not captured in our extract and must be checked before the number is used in the final report.

## 6. Relevance to our simulator
Public trace for our simulator: https://github.com/S-Lab-System-Group/HeliosData [found in paper].
