# F05 — Gavel (foundational)

**Full citation:** D. Narayanan, K. Santhanam, F. Kazhamiaka, A. Phanishayee, M. Zaharia, "Heterogeneity-Aware Cluster Scheduling Policies for Deep Learning Workloads," 14th USENIX Symposium on Operating Systems Design and Implementation (OSDI 20), 2020.
**DOI / link:** https://www.usenix.org/conference/osdi20/presentation/narayanan-deepak
**Type:** Conference (USENIX OSDI 2020)     **Group:** G2 (foundational)
**How found:** Backward snowballing (cited by S01, P01, P06, P07, P09–P14)
**Quality score:** 6 / 6

> Short note: foundational and survey papers are used for background, baselines and snowballing, and are not fully extracted (method §3).

## Summary
Makes existing scheduling policies heterogeneity-aware by expressing allocations as the fraction of time each job spends on each accelerator type [Abstract p2; p3].

## Key numbers
| Metric | Result | Compared to | Source |
|:--|:--|:--|:--|
| Makespan / average JCT | 1.4× / 3.5× better | heterogeneity-agnostic policies | p2 |
| Heterogeneity example | ResNet-50 nearly 10× faster on V100 than K80; A3C only 2× | — | p2 |
