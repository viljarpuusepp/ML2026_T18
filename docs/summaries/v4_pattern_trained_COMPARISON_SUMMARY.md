# V4 trained on pattern labels: comparison with the same metrics as V3 and V5

KNN, Random Forest and Histogram Gradient Boosting were trained on the V4 pattern labels alone, with the same 23 trajectories (535,572 records), features, episodes and five held-out trajectory folds as V5. Thresholds were chosen inside each fold's training data. Rare Cluster and Isolation Forest use no labels, so the archived V4 predictions are used. Truth V1 and ReachU are fixed rules. All numbers are held-out (out-of-fold). Labels are reference decisions, not verified physical positions.

Reproduce from the repository root with a new output directory (scikit-learn 1.9.1 was used for the numbers below):

```sh
python production/rerun_scripts/run_v4_pattern_comparison.py --output "/path/to/v4_pattern_comparison"
```

The row-level outputs of this run are not stored in the repository.

## A. V4 trained on pattern labels, held-out, scored against V4 pattern labels (535,572 records)

| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention | ROC AUC | 10 s windows emptied | 15 min windows kept |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KNN | 166,797 | 44,501 | 22,805 | 301,469 | 78.94% | 87.97% | 83.21% | 60.55% | 0.921 | 48,342 | 10,542 / 12,319 (85.58%) |
| Random Forest | 172,249 | 26,507 | 17,353 | 319,463 | 86.66% | 90.85% | 88.71% | 62.89% | 0.974 | 45,969 | 10,633 / 12,319 (86.31%) |
| Histogram Gradient Boosting | 172,314 | 25,465 | 17,288 | 320,505 | 87.12% | 90.88% | 88.96% | 63.07% | 0.976 | 46,042 | 10,531 / 12,319 (85.49%) |
| RF or HGB | 174,278 | 28,440 | 15,324 | 317,530 | 85.97% | 91.92% | 88.84% | 62.15% | — | 47,795 | 10,388 / 12,319 (84.33%) |
| RF and HGB | 170,285 | 23,532 | 19,317 | 322,438 | 87.86% | 89.81% | 88.82% | 63.81% | — | 44,236 | 10,755 / 12,319 (87.30%) |
| Rare Cluster | 24,870 | 164,736 | 164,732 | 181,234 | 13.12% | 13.12% | 13.12% | 64.60% | — | 49,478 | 7,078 / 12,319 (57.46%) |
| Isolation Forest | 10,795 | 199,681 | 178,807 | 146,289 | 5.13% | 5.69% | 5.40% | 60.70% | 0.136 | 54,447 | 6,816 / 12,319 (55.33%) |
| Truth V1 | 16,834 | 15,299 | 172,768 | 330,671 | 52.39% | 8.88% | 15.18% | 94.00% | — | 7,539 | 11,683 / 12,319 (94.84%) |
| ReachU | 80,658 | 126,112 | 108,944 | 219,858 | 39.01% | 42.54% | 40.70% | 61.39% | — | 13,741 | 11,338 / 12,319 (92.04%) |

## B. Shared reference: 362,608 V3 direct-manual records (precision / recall / F1 / FP)

| Method | V3 · 36-feature experiment | V4 · archived | V4 · trained on pattern labels | V5 · union labels |
| --- | --- | --- | --- | --- |
| KNN | 39.98% / 25.07% / 30.82% / 2,693 | — | 2.88% / 60.45% / 5.50% / 145,828 | 2.86% / 60.89% / 5.47% / 147,738 |
| Random Forest | 80.39% / 26.24% / 39.57% / 458 | — | 2.17% / 43.36% / 4.14% / 139,652 | 2.18% / 43.73% / 4.15% / 140,509 |
| Histogram Gradient Boosting | 83.25% / 26.68% / 40.41% / 384 | — | 2.18% / 43.17% / 4.14% / 138,844 | 2.19% / 43.63% / 4.16% / 139,695 |
| RF or HGB | 77.80% / 26.75% / 39.81% / 546 | — | 2.14% / 43.54% / 4.08% / 142,417 | 2.15% / 43.92% / 4.10% / 142,990 |
| RF and HGB | 86.35% / 26.17% / 40.17% / 296 | — | 2.21% / 42.98% / 4.20% / 136,079 | 2.21% / 43.43% / 4.21% / 137,214 |
| Rare Cluster | 2.02% / 28.41% / 3.76% / 98,825 | 4.65% / 75.21% / 8.76% / 110,295 | — | 4.65% / 75.21% / 8.76% / 110,295 |
| Isolation Forest | 2.38% / 49.96% / 4.55% / 146,353 | 2.64% / 48.28% / 5.00% / 127,455 | — | 2.64% / 48.28% / 5.00% / 127,455 |
| Truth V1 | 28.65% / 44.19% / 34.76% / 7,876 | — | 19.60% / 44.49% / 27.21% / 13,060 | 19.60% / 44.49% / 27.21% / 13,060 |
| ReachU | 2.83% / 42.23% / 5.30% / 103,942 | — | 2.83% / 42.23% / 5.30% / 103,942 | 2.83% / 42.23% / 5.30% / 103,942 |

## C. 15-minute windows kept

| Method | V3 · 11,619 windows | V4 · archived | V4 · trained on pattern labels | V5 · archived |
| --- | --- | --- | --- | --- |
| KNN | 99.35% | — | 10,542 / 12,319 (85.58%) | 10,439 / 12,319 (84.74%) |
| Random Forest | 99.99% | — | 10,633 / 12,319 (86.31%) | 10,565 / 12,319 (85.76%) |
| Histogram Gradient Boosting | 99.98% | — | 10,531 / 12,319 (85.49%) | 10,429 / 12,319 (84.66%) |
| RF or HGB | 99.98% | — | 10,388 / 12,319 (84.33%) | 10,293 / 12,319 (83.55%) |
| RF and HGB | 99.99% | — | 10,755 / 12,319 (87.30%) | 10,681 / 12,319 (86.70%) |
| Rare Cluster | 71.79% | 7,078 / 12,319 (57.46%) | — | 7,078 / 12,319 (57.46%) |
| Isolation Forest | 51.10% | 6,816 / 12,319 (55.33%) | — | 6,816 / 12,319 (55.33%) |
| Truth V1 | 97.81% | — | 11,683 / 12,319 (94.84%) | 11,683 / 12,319 (94.84%) |
| ReachU | 93.70% | — | 11,338 / 12,319 (92.04%) | 11,338 / 12,319 (92.04%) |

## D. V4 trained on pattern labels, scored against V4 transition labels

| Method | Precision / Recall / F1 / FP |
| --- | --- |
| KNN | 15.91% / 50.03% / 24.15% / 177,670 |
| Random Forest | 15.79% / 46.68% / 23.59% / 167,379 |
| Histogram Gradient Boosting | 15.94% / 46.89% / 23.79% / 166,261 |
| RF or HGB | 15.87% / 47.85% / 23.83% / 170,549 |
| RF and HGB | 15.85% / 45.71% / 23.54% / 163,091 |
| Rare Cluster | 12.81% / 36.14% / 18.92% / 165,313 |
| Isolation Forest | 11.29% / 35.34% / 17.11% / 186,718 |
| Truth V1 | 30.37% / 14.52% / 19.65% / 22,373 |
| ReachU | 16.79% / 51.65% / 25.34% / 172,049 |

The V3 column comes from the [36-feature V3 summary](truth_v3_OPTIMAL_FEATURES_SUMMARY.md). V3 coverage uses 11,619 occupied 15-minute windows of application-filtered data; V4 and V5 share 12,319 windows over all applications.

## Checks

- The archived V5 predictions, scored with the same code, reproduce the published [V5 table](truth_v5_COMPARISON_SUMMARY.md) exactly (TP, FP, FN, TN for all nine methods).
- KNN, Rare Cluster, Isolation Forest, Truth V1 and ReachU match an earlier run of the same script with scikit-learn 1.8.0 exactly, including 15-minute coverage.
- Random Forest and HGB differ slightly between the two scikit-learn versions: F1 by at most 0.13 points against V4 pattern labels and at most 0.03 points against V3 direct-manual labels. With 1.8.0, F1 against V4 pattern labels was RF 88.64%, HGB 88.89%, RF or HGB 88.71%, RF and HGB 88.81%.

## What it means

- Trained on V4, the tree models reproduce the V4 pattern labels well (F1 about 89%, KNN 83%). This is almost the same as the V5 models (88.14% on V5), because V5 is mostly V4 pattern labels (189,602 of 194,204 suspicious records).
- On the 362,608 V3 direct-manual records, the same V4 models score only about 4% F1 (V3 models: about 40%). V4 labels mark a much broader pattern, about 35% of all records, than the V3 manual flags.
- V4-trained models remove about 37% of records and keep only about 85% of 15-minute windows, so V4- and V5-trained models do not meet the 15-minute requirement. On V3 data, the V3 models keep 99.9% of windows, and the away-and-back and majority filters keep 100%.
