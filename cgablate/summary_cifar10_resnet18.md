# Results: cifar10_resnet18

Test accuracy (%) at the best-validation epoch: mean ± 95% CI (t), median, number of seeds. All runs count; a run that diverged before its first evaluation scores at chance (10%). *Failed* = diverged or best validation accuracy below 20% (chance + 10). The last column repeats the mean over the runs that did not fail (sensitivity check).

| Config | Test acc. | Median | n | Failed | Final train loss | Sec/step | Peak mem (GB) | Test acc., runs that trained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adam | 90.95 ± 0.94 | 91.10 | 3 | 0 | 0.1315 | 0.0573 | 0.61 | 90.95 (n=3) |
| adamw | 91.04 ± 0.40 | 91.06 | 3 | 0 | 0.09414 | 0.0602 | 0.61 | 91.04 (n=3) |
| amsgrad | 90.17 ± 0.02 | 90.17 | 3 | 0 | 0.2303 | 0.0599 | 0.65 | 90.17 (n=3) |
| coba-V0 | 87.57 ± 0.45 | 87.62 | 3 | 0 | 0.1992 | 0.0864 | 0.75 | 87.57 (n=3) |
| coba-V1 | 85.46 ± 0.41 | 85.41 | 3 | 0 | 0.2709 | 0.0872 | 0.75 | 85.46 (n=3) |
| pvttcg-V0 | 91.12 ± 0.43 | 91.18 | 3 | 0 | 0.1655 | 0.0929 | 0.70 | 91.12 (n=3) |
| pvttcg-V1 | 89.87 ± 0.73 | 89.92 | 3 | 0 | 0.1594 | 0.0912 | 0.70 | 89.87 (n=3) |
| scg-V0 | 90.63 ± 0.13 | 90.64 | 3 | 0 | 0.1142 | 0.0876 | 0.70 | 90.63 (n=3) |
| scg-V1 | 91.27 ± 0.78 | 91.39 | 3 | 0 | 0.09617 | 0.0917 | 0.70 | 91.27 (n=3) |
| sgd | 90.50 ± 0.88 | 90.45 | 3 | 0 | 0.1215 | 0.0607 | 0.56 | 90.50 (n=3) |
| vttcg-V0 | 87.36 ± 7.25 | 88.04 | 3 | 0 | 0.3096 | 0.0912 | 0.70 | 87.36 (n=3) |
| vttcg-V1 | 90.80 ± 0.72 | 90.65 | 3 | 0 | 0.1166 | 0.0905 | 0.70 | 90.80 (n=3) |

## RQ1: does the conjugate term matter? (V0 − V1, paired by seed)

Best tuned baseline: **adamw**. C = (V0 − V1) / (V0 − best baseline), bootstrap 95% CI; reported only when V0 differs from the best baseline.

| Method | V0 − V1 (pp) | p (paired t) | p (Holm) | p (Wilcoxon) | C | n | V0 − V1, seeds where both trained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| coba | 2.11 ± 0.62 | 0.0046 | 0.0183 | 0.2500 | -0.61 [-0.71, -0.53] | 3 | 2.11 (n=3) |
| scg | -0.64 ± 0.86 | 0.0856 | 0.1712 | 0.2500 | 1.55 [0.73, 2.67] | 3 | -0.64 (n=3) |
| vttcg | -3.44 ± 7.95 | 0.2040 | 0.2040 | 0.2500 | 0.93 [0.65, 1.01] | 3 | -3.44 (n=3) |
| pvttcg | 1.25 ± 1.13 | 0.0415 | 0.1244 | 0.2500 | n/a (V0 not different from best baseline) | 3 | 1.25 (n=3) |

Note: with n = 3 the smallest possible two-sided Wilcoxon p is 0.25, so it serves only as a robustness check.

## Time to target (val acc ≥ 87.12%, 95% of AdamW)

| Config | Epochs (mean) | Train time to target, min (mean) | Runs reaching target |
| --- | --- | --- | --- |
| adam | 12.3 | 4.1 | 3/3 |
| adamw | 9.3 | 3.3 | 3/3 |
| amsgrad | 15.0 | 5.3 | 3/3 |
| coba-V0 | 14.0 | 7.1 | 3/3 |
| coba-V1 | - | - | 0/3 |
| pvttcg-V0 | 12.7 | 6.9 | 3/3 |
| pvttcg-V1 | 13.0 | 6.9 | 3/3 |
| scg-V0 | 10.3 | 5.3 | 3/3 |
| scg-V1 | 10.7 | 5.7 | 3/3 |
| sgd | 11.7 | 4.1 | 3/3 |
| vttcg-V0 | 16.0 | 8.5 | 2/3 |
| vttcg-V1 | 12.3 | 6.5 | 3/3 |

## RQ3: conjugacy (median over the second half of training)

kappa near 0 = conjugate. `step` uses successive parameter updates (all optimizers); `dir` uses the raw CG directions D_t, D_{t-1}. rho = |CG correction| / |g|.

| Config | kappa (step) | kappa (dir) | rho | Negative-curvature steps |
| --- | --- | --- | --- | --- |
| adam | 0.939 | - | - | 0/21 |
| adamw | 0.845 | - | - | 0/21 |
| amsgrad | 0.939 | - | - | 0/21 |
| coba-V0 | 0.874 | 0.348 | 1.56e-07 | 0/21 |
| coba-V1 | 0.919 | 0.247 | 0 | 0/21 |
| pvttcg-V0 | 0.953 | 0.962 | 4.33 | 0/21 |
| pvttcg-V1 | 0.23 | 0.238 | 0 | 0/21 |
| scg-V0 | 0.947 | 0.689 | 0.56 | 0/21 |
| scg-V1 | 0.921 | 0.348 | 0 | 0/21 |
| sgd | 0.589 | - | - | 0/21 |
| vttcg-V0 | 0.956 | 0.942 | 3.29 | 0/21 |
| vttcg-V1 | 0.251 | 0.342 | 0 | 0/21 |
