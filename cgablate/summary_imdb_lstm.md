# Results: imdb_lstm

Test accuracy (%) at the best-validation epoch: mean ± 95% CI (t), median, number of seeds. All runs count; a run that diverged before its first evaluation scores at chance (50%). *Failed* = diverged or best validation accuracy below 60% (chance + 10). The last column repeats the mean over the runs that did not fail (sensitivity check).

| Config | Test acc. | Median | n | Failed | Final train loss | Sec/step | Peak mem (GB) | Test acc., runs that trained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adam | 85.84 ± 0.42 | 86.00 | 10 | 0 | 0.009331 | 0.0261 | 0.48 | 85.84 (n=10) |
| adamw | 85.12 ± 0.58 | 85.11 | 10 | 0 | 0.006155 | 0.0266 | 0.48 | 85.12 (n=10) |
| amsgrad | 85.38 ± 0.11 | 85.44 | 10 | 0 | 0.1842 | 0.0262 | 0.50 | 85.38 (n=10) |
| coba-V0 | 86.34 ± 0.48 | 86.26 | 10 | 0 | 0.0007944 | 0.0305 | 0.53 | 86.34 (n=10) |
| coba-V1 | 85.97 ± 0.30 | 86.10 | 10 | 0 | 0.02116 | 0.0297 | 0.53 | 85.97 (n=10) |
| pvttcg-V0 | 66.46 ± 2.47 | 66.75 | 10 | 0 | 0.7046 | 0.0322 | 0.51 | 66.46 (n=10) |
| pvttcg-V1 | 86.30 ± 0.39 | 86.06 | 10 | 0 | 0.0007248 | 0.0311 | 0.51 | 86.30 (n=10) |
| scg-V0 | 86.75 ± 0.45 | 86.87 | 10 | 0 | 0.006975 | 0.0312 | 0.51 | 86.75 (n=10) |
| scg-V1 | 83.18 ± 8.34 | 86.69 | 10 | 1 | 0.07097 | 0.0312 | 0.51 | 86.87 (n=9) |
| sgd | 85.33 ± 2.47 | 86.40 | 10 | 0 | 0.07359 | 0.0283 | 0.47 | 85.33 (n=10) |
| vttcg-V0 | 69.76 ± 9.50 | 70.90 | 10 | 3 | 0.6482 | 0.0308 | 0.51 | 76.71 (n=7) |
| vttcg-V1 | 81.77 ± 7.99 | 85.22 | 10 | 1 | 0.08133 | 0.0303 | 0.51 | 85.30 (n=9) |

Settings replaced after diverging in final runs (pre-declared fallback to the next-best tuning trial): amsgrad (trials [11]), pvttcg-V0 (trials [8]).

## RQ1: does the conjugate term matter? (V0 − V1, paired by seed)

Best tuned baseline: **adam**. C = (V0 − V1) / (V0 − best baseline), bootstrap 95% CI; reported only when V0 differs from the best baseline.

| Method | V0 − V1 (pp) | p (paired t) | p (Holm) | p (Wilcoxon) | C | n | V0 − V1, seeds where both trained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coba | 0.36 ± 0.29 | 0.0189 | 0.0385 | 0.0117 | n/a (V0 not different from best baseline) | 10 | 0.36 (n=10) |
| scg | 3.57 ± 8.39 | 0.3607 | 0.3607 | 0.8457 | 3.89 [-0.80, 14.82] | 10 | -0.13 (n=9) |
| vttcg | -12.00 ± 8.77 | 0.0128 | 0.0385 | 0.0039 | 0.75 [0.36, 0.99] | 10 | -8.66 (n=7) |
| pvttcg | -19.83 ± 2.38 | 0.0000 | 0.0000 | 0.0020 | 1.02 [1.00, 1.05] | 10 | -19.83 (n=10) |

Note: with n = 10 the smallest possible two-sided Wilcoxon p is 0.001953, so it serves only as a robustness check.

## Time to target (val acc ≥ 83.18%, 95% of AdamW)

| Config | Epochs (mean) | Train time to target, min (mean) | Runs reaching target |
| --- | --- | --- | --- |
| adam | 3.4 | 0.5 | 10/10 |
| adamw | 3.4 | 0.5 | 10/10 |
| amsgrad | 5.3 | 0.8 | 10/10 |
| coba-V0 | 1.4 | 0.2 | 10/10 |
| coba-V1 | 3.0 | 0.5 | 10/10 |
| pvttcg-V0 | - | - | 0/10 |
| pvttcg-V1 | 2.0 | 0.4 | 10/10 |
| scg-V0 | 2.8 | 0.5 | 10/10 |
| scg-V1 | 1.9 | 0.3 | 9/10 |
| sgd | 4.3 | 0.7 | 9/10 |
| vttcg-V0 | 10.5 | 1.9 | 2/10 |
| vttcg-V1 | 3.6 | 0.6 | 9/10 |

## RQ3: conjugacy (median over the second half of training)

kappa near 0 = conjugate. `step` uses successive parameter updates (all optimizers); `dir` uses the raw CG directions D_t, D_{t-1}. rho = |CG correction| / |g|.

| Config | kappa (step) | kappa (dir) | rho | Negative-curvature steps |
| --- | --- | --- | --- | --- |
| adam | 1 | - | - | 36/70 |
| adamw | 0.999 | - | - | 37/70 |
| amsgrad | 0.976 | - | - | 0/70 |
| coba-V0 | 1 | 0.995 | 1.19e-06 | 30/70 |
| coba-V1 | 1 | 0.999 | 0 | 37/70 |
| pvttcg-V0 | 1.01 | 1 | 1.38 | 37/70 |
| pvttcg-V1 | 0.74 | 0.961 | 0 | 48/70 |
| scg-V0 | 1 | 0.995 | 0.000397 | 30/70 |
| scg-V1 | 1 | 0.991 | 0 | 14/70 |
| sgd | 0.993 | - | - | 10/70 |
| vttcg-V0 | 0.996 | 0.999 | 1.62 | 22/70 |
| vttcg-V1 | 0.776 | 0.737 | 0 | 36/70 |
