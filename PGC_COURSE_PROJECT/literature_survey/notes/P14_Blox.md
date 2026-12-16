# P14 — Blox

**Full citation:** S. Agarwal, A. Phanishayee, S. Venkataraman, "Blox: A Modular Toolkit for Deep Learning Schedulers," Proc. Nineteenth European Conference on Computer Systems (EuroSys '24), pp. 1093–1109, 2024.
**DOI / link:** https://doi.org/10.1145/3627703.3629583
**Full text read:** arXiv 2312.12621 (author version) → converted to `markdown_papers/G5_simulators/P14.md`
**Type:** Conference (EuroSys 2024)     **Group:** G5 (Modular scheduler toolkit / simulator)
**How found:** Database search (arXiv S5, OpenAlex S5)
**Quality score:** 6 / 6  (Q1=1, Q2=1, Q3=1, Q4=1, Q5=1, Q6=1)

> Page numbers are PDF page numbers of the downloaded file (USENIX PDFs have a cover page, so PDF page 2 is printed page 1).
> Facts were taken from targeted extraction of the converted Markdown (abstract, results, setup and limitation sentences), not from a full cover-to-cover reading.

## 1. Problem addressed
It is hard to prototype and compare DL scheduling policies across workloads, and to combine techniques from different papers, because each work builds its own stack or targets one enterprise stack. [Abstract, p1]

## 2. Approach (the core idea)
Blox defines core abstractions for DL scheduling, implements several existing schedulers with them, checks their fidelity by reproducing prior results, and runs the same code in simulation and on a real cluster. [Abstract p1; p2]

## 3. Methodology
- Decision: any (admission, scheduling, placement policies are modules)
- Policy type: toolkit; FIFO, SRTF, LAS, Pollux and others implemented [p6, p9]
- Cluster model: 128 GPUs, 4 × V100 per server (simulated, unless stated) [p5]; real GPU cluster on AWS [p2]
- Objective: average JCT, responsiveness
- Workload: Philly trace at several arrival rates [p9]
- Evaluation: simulation validated against real runs [p2]

## 4. Results (numbers copied exactly)
| Metric | Their result | Compared to | Source |
|:--|:--|:--|:--|
| Simulator fidelity | JCT within 6.1 % on average | real runs on AWS | p2 |
| Re-implementation fidelity | maximum deviation 2.4 % | Pollux open-source implementation | p6 |
| Admission control + LAS | average JCT 27.3 % lower with Accept-1.2× | Accept-All | p8, p9 |
| Loss-based termination | about 44 % lower average JCT (FIFO, Philly, 7 jobs/h) | epoch-based termination | p10 |
| Bandwidth-aware placement | 58.7 → 86.5 Gbps observed bandwidth, with 14 extra lines of code | random placement | p10 |

## 5. Gap
- **Gap stated by the authors:** Not stated in our extract.
- **Gap we observe (our reasoning):** Validated on AWS V100 servers; not on a small single-node lab machine.

## 6. Relevance to our simulator
Most relevant for our build: shows how to structure a simulator so the same policy code runs in simulation and on real GPUs. Code: https://github.com/msr-fiddle/blox [found in paper].
