# Truth v3 model comparison

The same 24 trajectories contribute 455,740 filtered records. The reference contains 10,167 suspicious records, including 1,505 newly marked v3 records. The existing case-sensitive first-dataset application allowlist excludes 49 other newly marked first-dataset records.

The five-fold results below hold out whole trajectories. Positive means suspicious. The direct-manual population contains v2 manual labels and new v3 marks; labels remain inspection decisions, not verified physical accuracy. Training also includes inferred and rule-generated labels.

| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rare_cluster | 2,106 | 125,040 | 5,122 | 237,035 | 1.66% | 29.14% | 3.13% | 65.57% |
| isolation_forest | 3,585 | 148,343 | 3,643 | 213,732 | 2.36% | 49.60% | 4.51% | 58.86% |
| knn | 1,895 | 5,862 | 5,333 | 356,213 | 24.43% | 26.22% | 25.29% | 97.90% |
| truth_v1 | 3,203 | 8,273 | 4,025 | 353,802 | 27.91% | 44.31% | 34.25% | 96.89% |
| reachu | 3,070 | 109,079 | 4,158 | 252,996 | 2.74% | 42.47% | 5.14% | 69.63% |

## Newly added manual suspicious records

This set contains only positive labels. Recall is the percentage flagged among the 1,505 added records; precision cannot be assessed from this positive-only set.

| Method | Flagged | Missed | Recall |
|---|---:|---:|---:|
| rare_cluster | 1,476 | 29 | 98.07% |
| isolation_forest | 41 | 1,464 | 2.72% |
| knn | 1,361 | 144 | 90.43% |
| truth_v1 | 1,013 | 492 | 67.31% |
| reachu | 483 | 1,022 | 32.09% |

## Interpretation

KNN is supervised and is retrained on the updated labels. Rare cluster and Isolation Forest are fitted without labels; if input features and folds are unchanged, label edits do not themselves alter their predictions. Truth v1 and ReachU are unchanged rules.

The rule-generated portion of the reference is not independent evidence for evaluating Truth v1. The comparison evaluates agreement with manual and inherited labels; timestamps and tower positions are uncertain. Manual suspicious labels are concentrated in a few trajectories. Full-fit results on these trajectories are in-sample; use out-of-fold results for held-out comparisons. The fixed cluster cutoffs and KNN threshold selection were not tuned on outer test labels.

See `results/metrics_by_trajectory_and_origin.csv` for variation across trajectories and label origins, `results/previous_vs_v3_labels.csv` for previous and new predictions scored on the same updated labels, `results/coverage_10_seconds.csv` for original-timestamp coverage, `FEATURES.md` for inputs, and `README.md` for reproduction and output descriptions.

Model configuration and feature choices were informed by previous experiments on these trajectories. Although each out-of-fold prediction was fitted without that trajectory, the overall experiment is not a fully untouched external test of the entire model-selection process.
