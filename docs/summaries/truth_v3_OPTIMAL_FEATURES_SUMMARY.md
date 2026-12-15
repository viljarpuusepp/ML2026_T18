# Truth v3 comparison — selected 36-feature supervised input

23 newer trajectories and 449,045 application-filtered records; 362,608 direct manual labels (7,156 suspicious). The first dataset is excluded. KNN, RF and HGB use 36 record features; rare cluster uses 35 episode features and clean Isolation Forest eight. Rule baselines use the historical v3 decisions. The 36-feature HGB result was previously reproduced and reused only after verifying the input hashes, feature/configuration, steps and folds. Other fitted methods are refitted in these same five group folds.

## Held-out comparison

Precision, recall, F1, counts and AUC use direct manual reference decisions. Retained records and coverage use all 449,045 input records. Undefined AUC is shown as nan (no continuous score). The thresholds are tuned only in training groups. Feature selection used these same trajectories; this is not an independent external test of the chosen feature set.

| Method | Precision | Recall | F1 | TP | FP | FN | TN | ROC AUC | Retained | Retention | 10s coverage | 15min coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rare_cluster | 2.02% | 28.41% | 3.76% | 2,033 | 98,825 | 5,123 | 256,627 | nan | 326,674 | 72.75% | 71.78% | 71.79% |
| isolation_forest | 2.38% | 49.96% | 4.55% | 3,575 | 146,353 | 3,581 | 209,099 | 0.585 | 252,818 | 56.30% | 55.42% | 51.10% |
| knn | 39.98% | 25.07% | 30.82% | 1,794 | 2,693 | 5,362 | 352,759 | 0.624 | 441,421 | 98.30% | 98.90% | 99.35% |
| random_forest | 80.39% | 26.24% | 39.57% | 1,878 | 458 | 5,278 | 354,994 | 0.442 | 444,341 | 98.95% | 99.65% | 99.99% |
| hist_gradient_boosting | 83.25% | 26.68% | 40.41% | 1,909 | 384 | 5,247 | 355,068 | 0.361 | 444,316 | 98.95% | 99.62% | 99.98% |
| either_model | 77.80% | 26.75% | 39.81% | 1,914 | 546 | 5,242 | 354,906 | nan | 444,123 | 98.90% | 99.58% | 99.98% |
| both_models | 86.35% | 26.17% | 40.17% | 1,873 | 296 | 5,283 | 355,156 | nan | 444,534 | 99.00% | 99.68% | 99.99% |
| truth_v1 | 28.65% | 44.19% | 34.76% | 3,162 | 7,876 | 3,994 | 347,576 | nan | 435,758 | 97.04% | 97.29% | 97.81% |
| reachu | 2.83% | 42.23% | 5.30% | 3,022 | 103,942 | 4,134 | 251,510 | nan | 313,134 | 69.73% | 92.11% | 93.70% |

## Files

- `results/out_of_fold/<trajectory>/` and `results/full_fit/<trajectory>/`: labeled, retained, suspicious and manual FP/FN CSVs for all nine methods. Full-fit decisions are in-sample; use held-out outputs for comparison.
- `results/comparison/<trajectory>_comparison.csv`: per-method flags for Trace, including the five original filter keys and four tree/ensemble keys.
- `results/agreement_metrics.csv`: all-label and manual confusion counts, F1, retention, AUC and AP (aggregate and outer folds).
- `results/metrics_by_trajectory.csv`, `results/coverage.csv`: trajectory-level diagnostics.
- `model_run/models/`, `model_run/*_predictions.npz`: full-fit model bundles, exact decisions and scores. Thresholds are recorded in method-specific NPZs.
- `metadata.json`, `input_audit.csv`: settings and provenance. See the repository model guide for feature and model explanations.

No model output is verified physical truth. Coverage counts originally occupied timestamp bins only.


## Thresholds

Thresholds were selected to maximize F1 on direct manual validation rows from training groups only.

| Fold | KNN | Random Forest | HGB |
|---|---:|---:|---:|
| 1 | 0.600 | 0.950 | 0.975 |
| 2 | 0.500 | 0.775 | 0.950 |
| 3 | 0.400 | 0.825 | 0.925 |
| 4 | 0.500 | 0.800 | 0.900 |
| 5 | 0.500 | 0.650 | 0.950 |
| Full fit | 0.500 | 0.825 | 0.950 |

## Interpretation

On direct manual labels, HGB has the highest decision F1 (40.41%); the AND ensemble has higher precision (86.35%) and slightly lower F1 (40.17%). The weaker pooled HGB ROC AUC (0.361) warns that ranking across trajectories is not strong even though the fold-specific decisions improve F1. These results are not interchangeable with the all-label ROC AUC. KNN improves F1 over the earlier same-population 25.12% result but remains below Truth v1 at 34.76%; the new comparison uses common folds without the first dataset. The original published rare-cluster and Isolation Forest results also used a different training population. The new runs therefore compare methods on matched held-out trajectories, not a controlled one-variable feature ablation for every model.

Training and prediction of the exact grouped Random Forest experiment took approximately 180 seconds; KNN took 1,072 seconds (including full-fit training and scoring, not CSV export). The previous HGB run was reused, not timed again. These are not equivalent to earlier inference-only benchmarks.

The full-fit predictor was tested on e_6620_BC_825 (3,082 records) and reproduced all nine fitted decisions exactly. All 2,070 CSV partitions were checked against row identifiers and flags during export.

## ROC comparison

![Held-out Truth v3 selected-feature ROC](../figures/truth_v3_optimal_features_roc.png)

The chart uses all 449,045 Truth v3 reference labels; the table above uses the direct-manual subset for accuracy metrics. The OR and AND markers combine only Random Forest and Histogram Gradient Boosting flags. Isolation Forest is a standalone baseline.

[Transparent-background ROC PNG](../figures/truth_v3_optimal_features_roc_transparent.png)

[Model guide](../models/MODEL_GUIDE.md) and [reproduction guide](../reproduce.md#selected-truth-v3-feature-set-comparison). Row-level outputs remain in the external run directory `truth_v3_model_comparison_optimal_features`.
