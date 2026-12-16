# Results: field-six

6 questions; failures count as incorrect. Baseline: Uniform-24.

| Method | Acc. | Answered/Failed | Frames (mean) | Calls (mean) | Input tok | Output tok | Latency mean / p95 (s) | Early stop |
|---|---:|---|---:|---:|---:|---:|---|---:|
| Uniform-24 | 33.3% (2/6) | 6/0 | 24.0 | 1.0 | 3530 | 32 | 48.6 / 53.8 | 0% |
| Adaptive-24 | 33.3% (2/6) | 6/0 | 10.7 | 1.3 | 2542 | 50 | 36.4 / 118.1 | 83% |

## Paired difference vs Uniform-24 (method − baseline, pp)

| Method | Diff (pp) | 95% CI (question bootstrap) | 95% CI (video cluster) | McNemar (method-only / baseline-only), p |
|---|---:|---|---|---|
| Adaptive-24 | +0.0 | [0.0, 0.0] | [0.0, 0.0] (6 videos) | 0/0, p=1 |

Failures count as incorrect. Secondary comparisons are exploratory. Provenance is recorded, not independently certified.
