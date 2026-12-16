# F03 — Philly trace analysis (foundational)

**Full citation:** M. Jeon, S. Venkataraman, A. Phanishayee, J. Qian, W. Xiao, F. Yang, "Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads," 2019 USENIX Annual Technical Conference (USENIX ATC 19), 2019.
**DOI / link:** https://www.usenix.org/conference/atc19/presentation/jeon
**Type:** Conference (USENIX ATC 2019)     **Group:** G4 (foundational)
**How found:** Database search (arXiv and OpenAlex S1, S2, S3, S5)
**Quality score:** 5 / 6

> Short note: foundational and survey papers are used for background, baselines and snowballing, and are not fully extracted (method §3).

## Summary
Characterises DNN training workloads in Microsoft's multi-tenant GPU cluster (Philly); the trace became the standard public DL workload [Abstract p2].

## Key numbers
| Metric | Result | Compared to | Source |
|:--|:--|:--|:--|
| GPU utilisation of jobs in use | around 52 % on average | — | p3 |
| Failed jobs | around 30 % killed or unsuccessful | — | p3 |
| Cause of queueing delay | fragmentation: 59.4 % (2–4 GPU), 74.2 % (5–8 GPU), 97.9 % (>8 GPU) of delays | fair-share delay | p6 (Table 2) |
