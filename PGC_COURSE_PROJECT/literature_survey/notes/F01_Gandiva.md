# F01 — Gandiva (foundational)

**Full citation:** W. Xiao, R. Bhardwaj, R. Ramjee, M. Sivathanu, N. Kwatra, Z. Han, P. Patel, X. Peng, H. Zhao, Q. Zhang, F. Yang, L. Zhou, "Gandiva: Introspective Cluster Scheduling for Deep Learning," 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18), 2018.
**DOI / link:** https://www.usenix.org/conference/osdi18/presentation/xiao
**Type:** Conference (USENIX OSDI 2018)     **Group:** G1 (foundational)
**How found:** Backward snowballing (cited by every included paper except P05)
**Quality score:** 5.5 / 6

> Short note: foundational and survey papers are used for background, baselines and snowballing, and are not fully extracted (method §3).

## Summary
Uses DL-specific knowledge (feedback-driven exploration, cyclic GPU memory use within a mini-batch) for time-slicing, migration and packing of jobs [Abstract p2; p3].

## Key numbers
| Metric | Result | Compared to | Source |
|:--|:--|:--|:--|
| Cluster utilisation | 26 % higher | real workload, 180-GPU cluster | p2 |
| Placement effect | 2-GPU jobs split across servers: ResNet-50 up to 47 %, InceptionV3 30 %, DeepSpeech 5 % slowdown | same-server placement | p5 |
