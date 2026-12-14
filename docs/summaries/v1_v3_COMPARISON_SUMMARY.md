# Filtered v3 and first-dataset comparison

The 455,740 input records come from 24 grouped trajectories. Reference labels combine 369,251 direct v2 manual transfers, 2,385 inferred duplicate resolutions and 84,104 Truth v1 rule decisions. The rule-derived reference labels are not independent ground truth.

The first dataset contributes 6,695 records after the exact allowlist; 9,180 NSMF records, including 51 labeled suspicious, were excluded. Its indoor and cell-type fields are missing.

## Trajectory-held-out results: direct manual labels

Each trajectory appears in one outer test fold only. Confusion counts and metrics below include only records carrying direct v2 manual labels; positive means suspicious. Models may have trained on rule-generated labels from other trajectories.

| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rare_cluster | 4,281 | 103,822 | 1,442 | 259,706 | 3.96% | 74.80% | 7.52% | 70.72% |
| isolation_forest | 3,544 | 148,381 | 2,179 | 215,147 | 2.33% | 61.93% | 4.50% | 58.86% |
| knn | 511 | 7,561 | 5,212 | 355,967 | 6.33% | 8.93% | 7.41% | 97.81% |
| truth_v1 | 2,190 | 9,286 | 3,533 | 354,242 | 19.08% | 38.27% | 25.47% | 96.89% |
| reachu | 2,587 | 109,549 | 3,136 | 253,979 | 2.31% | 45.20% | 4.39% | 69.63% |

See `results/metrics_by_label_origin.csv` for the three reference origins and all labels, and `results/metrics_by_trajectory_and_origin.csv` for individual trajectories. The Truth v1 method generated the v1-rule portion of the reference labels, so evaluating it against those same labels is circular. Full-fit metrics are in-sample and should not be compared as held-out performance.

## Original-timestamp coverage

Counts sum 10-second intervals observed within each trajectory. Empty input intervals are excluded; retained observations are not proven physically valid and timestamps can be unreliable.

| Method | Observed intervals | At least one retained record | No retained records |
| --- | ---: | ---: | ---: |
| rare_cluster | 130,147 | 92,132 | 38,015 |
| isolation_forest | 130,147 | 72,077 | 58,070 |
| knn | 130,147 | 128,064 | 2,083 |
| truth_v1 | 130,147 | 126,464 | 3,683 |
| reachu | 130,147 | 118,054 | 12,093 |

## Interpretation

This is a comparison of decisions, not verified physical accuracy. The new `indoor` and `celltype_name` fields are preserved but not model inputs in this rerun; evaluating them requires a separate experiment. No radius multiplier is applied. See `README.md` for the workflow and limitations.

## First dataset: trajectory-held-out results

These results cover the first dataset after the exact application filter. It has only 20 directly labeled suspicious records, so recall is sensitive to individual records.

| Method | TP | FP | FN | Precision | Recall | F1 | Retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rare_cluster | 20 | 4,469 | 0 | 0.45% | 100.00% | 0.89% | 2,206 |
| isolation_forest | 6 | 4,029 | 14 | 0.15% | 30.00% | 0.30% | 2,660 |
| knn | 16 | 250 | 4 | 6.02% | 80.00% | 11.19% | 6,429 |
| truth_v1 | 20 | 418 | 0 | 4.57% | 100.00% | 8.73% | 6,257 |
| reachu | 18 | 5,167 | 2 | 0.35% | 90.00% | 0.69% | 1,510 |

## Runtime and retained data

One sequential wall-clock run on this computer, using the full-fit models. Time includes reading each source CSV and required feature creation; model-loading time is separate. Truth v1 includes a temporary CSV write and reread. These are approximate implementation-specific timings, not a comparison of training costs. Retained counts are from held-out OOF decisions.

| Method | OOF records retained | Inference time, seconds | Model loading, seconds |
| --- | ---: | ---: | ---: |
| reachu | 314,644 | 3.05 | not applicable |
| truth_v1 | 442,015 | 73.41 | not applicable |
| rare_cluster | 329,099 | 5.42 | 1.68 |
| isolation_forest | 258,397 | 7.10 | 0.08 |
| knn | 444,285 | 142.45 | 0.04 |
