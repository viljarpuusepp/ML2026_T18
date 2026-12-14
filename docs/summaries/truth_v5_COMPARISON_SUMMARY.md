# Truth v5 model comparison

The 23 newer trajectories contain 535,572 records, including 194,204 v5-suspicious records. The first dataset is excluded; no application filter is applied. V5 is the union of v3 decisions and v4 pattern-based removals.

## Five-fold trajectory-held-out agreement against v5

Positive means suspicious/remove. Labels are reference decisions, including rule- and pattern-derived labels; these are not verified physical positions.

| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rare_cluster | 28,846 | 160,760 | 165,358 | 180,608 | 15.21% | 14.85% | 15.03% | 64.60% |
| isolation_forest | 14,418 | 196,058 | 179,786 | 145,310 | 6.85% | 7.42% | 7.13% | 60.70% |
| knn | 168,962 | 44,975 | 25,242 | 296,393 | 78.98% | 87.00% | 82.80% | 60.05% |
| random_forest | 173,224 | 26,915 | 20,980 | 314,453 | 86.55% | 89.20% | 87.85% | 62.63% |
| hist_gradient_boosting | 173,278 | 25,703 | 20,926 | 315,665 | 87.08% | 89.22% | 88.14% | 62.85% |
| either_model | 175,042 | 28,698 | 19,162 | 312,670 | 85.91% | 90.13% | 87.97% | 61.96% |
| both_models | 171,460 | 23,920 | 22,744 | 317,448 | 87.76% | 88.29% | 88.02% | 63.52% |
| truth_v1 | 18,883 | 13,250 | 175,321 | 328,118 | 58.77% | 9.72% | 16.69% | 94.00% |
| reachu | 82,599 | 124,171 | 111,605 | 217,197 | 39.95% | 42.53% | 41.20% | 61.39% |

## Agreement against the original v3 direct-manual decisions

This is a different reference on 362,608 matched records; it uses the original v3 decision rather than v5's union label. The subset does not cover v4-only records and is not independently verified physical ground truth.

| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rare_cluster | 5,382 | 110,295 | 1,774 | 245,157 | 4.65% | 75.21% | 8.76% | 68.10% |
| isolation_forest | 3,455 | 127,455 | 3,701 | 227,997 | 2.64% | 48.28% | 5.00% | 63.90% |
| knn | 4,357 | 147,738 | 2,799 | 207,714 | 2.86% | 60.89% | 5.47% | 58.06% |
| random_forest | 3,129 | 140,509 | 4,027 | 214,943 | 2.18% | 43.73% | 4.15% | 60.39% |
| hist_gradient_boosting | 3,122 | 139,695 | 4,034 | 215,757 | 2.19% | 43.63% | 4.16% | 60.61% |
| either_model | 3,143 | 142,990 | 4,013 | 212,462 | 2.15% | 43.92% | 4.10% | 59.70% |
| both_models | 3,108 | 137,214 | 4,048 | 218,238 | 2.21% | 43.43% | 4.21% | 61.30% |
| truth_v1 | 3,184 | 13,060 | 3,972 | 342,392 | 19.60% | 44.49% | 27.21% | 95.52% |
| reachu | 3,022 | 103,942 | 4,134 | 251,510 | 2.83% | 42.23% | 5.30% | 70.50% |

## Training and threshold selection

All five folds hold out entire trajectories. KNN and the two tree ensembles use two additional training-only grouped folds to choose thresholds by F1 against v5. Both unsupervised models and both rules use no labels for fitting. Either/both are fixed combinations of the tree decisions.

| Fold | KNN | Random forest | Histogram boosting |
|---|---:|---:|---:|
| 1 | 0.500 | 0.575 | 0.600 |
| 2 | 0.400 | 0.575 | 0.625 |
| 3 | 0.400 | 0.525 | 0.575 |
| 4 | 0.400 | 0.525 | 0.525 |
| 5 | 0.400 | 0.575 | 0.575 |

## Observed 10-second coverage

Intervals are counted per trajectory from the original timestamps; empty input intervals are excluded. A retained record is not necessarily physically correct, and timestamps may be wrong.
- rare_cluster: 132,852 observed intervals; 49,478 have no retained record.
- isolation_forest: 132,852 observed intervals; 54,447 have no retained record.
- knn: 132,852 observed intervals; 49,054 have no retained record.
- random_forest: 132,852 observed intervals; 46,597 have no retained record.
- hist_gradient_boosting: 132,852 observed intervals; 46,636 have no retained record.
- either_model: 132,852 observed intervals; 48,276 have no retained record.
- both_models: 132,852 observed intervals; 44,976 have no retained record.
- truth_v1: 132,852 observed intervals; 7,539 have no retained record.
- reachu: 132,852 observed intervals; 13,741 have no retained record.

There are 344 episodes with both positive and negative v5 records. Any method constrained to one decision per episode must disagree with at least 1,317 v5 record labels. The rule baselines need not share this constraint.

## Interpretation and limits

The v5 labels include v4 pattern-based removals, so v5 agreement measures how closely a method reproduces that combined decision; it does not establish accuracy against actual movement. Pattern labels and contextual model features may share structure. The per-trajectory and separate v3-manual tables are important because labels and errors are unevenly distributed.

Model choices and features were informed by earlier experiments on these trajectories. Although each out-of-fold prediction holds out its trajectory, this is not an untouched external evaluation of the entire model-selection process. Full-fit results on these same records are in-sample. Features use later observations and are intended for offline processing.
