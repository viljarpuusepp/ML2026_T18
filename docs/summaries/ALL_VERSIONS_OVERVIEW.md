# Overview of all label versions and best results

Positive means suspicious (remove). All model numbers are held-out: whole trajectories are left out of training, except the standalone V2 study, which tests later parts of one journey after training on earlier parts. Labels are reference decisions, not verified physical positions. Each version uses its own labels, so F1 values in different rows are **not directly comparable**; the shared-reference table below compares them on the same records.

## Label versions

| Version | What is marked suspicious | Data | Suspicious share |
|---|---|---|---:|
| V1 | Rule-based labels: circle overlap, speed and pattern rules (4G radius × 2) | Rule output; also fills records without manual labels in the V2 and V3 references | — |
| V2 | Manual jump labels | First dataset; later transferred to 24 filtered trajectories (455,740 records) | 5,723 of 369,251 direct-manual records (1.5%) |
| V3 | V2 manual labels plus new manual marks; rule-derived labels for the rest | 23 trajectories, 449,045 application-filtered records | 7,156 of 362,608 direct-manual records (2.0%) |
| V4 | Marielin's pattern labels (away from a coordinate and back within 20 rows); transition labels as a second reference | 23 trajectories, 535,572 records, all applications | 189,602 (35.4%) |
| V5 | V3 suspicious or V4 pattern | Same 535,572 records as V4 | 194,204 (36.3%) |

## Best result per version (on its own labels)

| Version | Best method | Precision | Recall | F1 | ReachU F1, same labels | 15-min windows kept by best method |
|---|---|---:|---:|---:|---:|---:|
| V2 (one journey, time-ordered folds, 13,602 test records) | Categorical naive Bayes | 34.41% | 55.17% | 42.38% | — | — |
| V2 labels on filtered v3 data (direct manual) | Truth V1 rules (partly circular) | 19.08% | 38.27% | 25.47% | 4.39% | — |
| V3 final labels (all 449,045 records) | HGB, 36 features | 91.27% | 42.75% | **58.23%** | 5.68% | 99.98% |
| V3 direct-manual records only | HGB, 36 features | 83.25% | 26.68% | 40.41% | 5.30% | 99.98% |
| V4 pattern labels | HGB trained on V4 | 87.12% | 90.88% | 88.96% | 40.70% | 85.49% |
| V5 union labels | HGB trained on V5 | 87.08% | 89.22% | 88.14% | 41.20% | 84.66% |

V1 labels are produced by rules, so the V1 rules serve as a baseline method rather than a model result. Against final V3 labels they reach 40.72% precision, 53.60% recall and 46.28% F1 (partly circular, because some V3 labels come from those rules).

## Same reference for all versions: 362,608 V3 direct-manual records

Precision / recall / F1 / false removals (FP). Each model is trained on its own version's labels and scored on the same manual records.

| Method | Trained on V3 (36 features) | Trained on V4 pattern | Trained on V5 union |
|---|---|---|---|
| KNN | 39.98% / 25.07% / 30.82% / 2,693 | 2.88% / 60.45% / 5.50% / 145,828 | 2.86% / 60.89% / 5.47% / 147,738 |
| Random Forest | 80.39% / 26.24% / 39.57% / 458 | 2.17% / 43.36% / 4.14% / 139,652 | 2.18% / 43.73% / 4.15% / 140,509 |
| HGB | 83.25% / 26.68% / **40.41%** / 384 | 2.18% / 43.17% / 4.14% / 138,844 | 2.19% / 43.63% / 4.16% / 139,695 |
| RF and HGB | **86.35%** / 26.17% / 40.17% / 296 | 2.21% / 42.98% / 4.20% / 136,079 | 2.21% / 43.43% / 4.21% / 137,214 |
| Truth V1 rules | 28.65% / 44.19% / 34.76% / 7,876 | 19.60% / 44.49% / 27.21% / 13,060 (V4/V5 data) | same as V4 |
| ReachU filter | 2.83% / 42.23% / 5.30% / 103,942 | 2.83% / 42.23% / 5.30% / 103,942 | same |

## Rule-based filters on V3 data (no training)

| Filter | Needs sorting | Records removed | 15-min windows kept | Impossible jumps left | F1 on V3 |
|---|---|---:|---:|---:|---:|
| No filter | | 0% | 100% | 3,901 | |
| ReachU current filter | no | 30.3% | 93.7% | 808 | 0.05 |
| Truth V1 rules | yes | 3.0% | 97.8% | 487 | 0.35 |
| No overlap with previous record | yes | 1.1% | 99.93% | 1,029 | 0.40 |
| Away and back, 15 minutes | yes | 1.5% | **100%** | **102** | 0.19 |
| Majority in the same minute | **no** | 0.7% | **100%** | 1,106 | 0.16 |

## Summary of the best metrics

- **Best against the manual labels:** HGB trained on V3 with 36 features. It reaches 58.23% F1 on final V3 labels (91.27% precision) and 40.41% F1 on direct-manual records (83.25% precision), against 5.68% and 5.30% for ReachU. It keeps 99.98% of 15-minute windows.
- **Highest F1 overall:** models trained on V4 or V5 (about 88–89% F1 on their own labels). These labels mark about 35% of records, so the models remove about 37% of records and keep only about 85% of 15-minute windows. On the V3 manual records the same models reach only about 4% F1.
- **Best simple filters:** the away-and-back filter keeps all 15-minute windows and leaves 102 impossible jumps, against 808 for ReachU. The majority-in-the-same-minute filter also keeps all windows and works on unsorted data as an SQL query (tested in SQLite, not in ReachU's database).
- Where ReachU was scored, the best method beats it on every version's own labels. On the shared manual reference, V4- and V5-trained models are at ReachU's level (4–5.5% F1 against 5.30%), while the V3-trained models and the V1 rules are far above it.

Sources: [V2 cross-validation](<../Supervised models/supervised_v2_episode_features_cv.md>), [V2 labels on v3 data](v1_v3_COMPARISON_SUMMARY.md), [V3 assessment](../PROJECT_COMPLETION_ASSESSMENT_TRUTH_V3.md), [V3 36-feature run](truth_v3_OPTIMAL_FEATURES_SUMMARY.md), [V4 trained on pattern labels](v4_pattern_trained_COMPARISON_SUMMARY.md), [V4 unsupervised](v4_SUMMARY.md), [V5](truth_v5_COMPARISON_SUMMARY.md), [rule-based filters](../../models/feature_engineering_v3/README.md), [label logic](../labels/labeling_logic.md).
