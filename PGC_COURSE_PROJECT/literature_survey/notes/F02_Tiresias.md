# F02 — Tiresias (foundational)

**Full citation:** J. Gu, M. Chowdhury, K. G. Shin, Y. Zhu, M. Jeon, J. Qian, H. Liu, C. Guo, "Tiresias: A GPU Cluster Manager for Distributed Deep Learning," 16th USENIX Symposium on Networked Systems Design and Implementation (NSDI 19), 2019.
**DOI / link:** https://www.usenix.org/conference/nsdi19/presentation/gu
**Type:** Conference (USENIX NSDI 2019)     **Group:** G1 (foundational)
**How found:** Database search (OpenAlex S1/S4/S6)
**Quality score:** 6 / 6

> Short note: foundational and survey papers are used for background, baselines and snowballing, and are not fully extracted (method §3).

## Summary
Addresses unpredictable training times and the all-or-nothing (gang) execution of DL jobs with least-attained-service style scheduling and placement that does not need job durations [Abstract p2].

## Key numbers
| Metric | Result | Compared to | Source |
|:--|:--|:--|:--|
| Average JCT | up to 5.5× better | YARN-CS (production) | p2, p11 |
| Makespan | 1.21× better | YARN-CS | p10 |
| Testbed | Michigan ConFlux cluster, 60 P100 GPUs | — | p2 |
