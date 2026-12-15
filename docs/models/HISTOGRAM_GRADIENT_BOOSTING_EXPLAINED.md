# Histogram Gradient Boosting (HGB) for trajectory filtering

This page explains the 36-feature HGB model used in the [final Truth v3 assessment](../PROJECT_COMPLETION_ASSESSMENT_TRUTH_V3.md). The model scores each record for suspicion; it does not estimate a corrected location or verify that a device made a physically impossible move.

## How the model learns

HGB is a supervised ensemble of decision trees. It starts with a constant score, then fits trees sequentially. Each new tree uses the gradient of the current weighted classification loss to learn how to adjust the existing predictions. For binary classification, the model adds the trees’ contributions on a log-odds scale, shrinks each contribution by the learning rate, and transforms the result into a score between 0 and 1. The score is **not a calibrated probability that a record is physically wrong**.

The **histogram** part means numerical feature values are grouped into bins before tree split search. Rather than testing every distinct gap or distance as a potential split, the learner compares candidate bin boundaries using summaries of the loss derivatives. This makes split search cheaper on large inputs. A tree can combine several signals: for example, a short time gap, large minimum circle separation and weak support from neighboring episodes could together raise the suspicion score. That is an illustration, not a split extracted from the fitted model.

Random Forest trains trees independently and averages their scores; HGB trains each tree to improve the current ensemble. Isolation Forest is an unsupervised baseline and is not part of HGB or either RF/HGB combination. The OR and AND ensembles combine the **binary flags** of the separately fitted RF and HGB models, not their scores.

## What the trajectory pipeline supplies

A location episode is a consecutive run with the same cell identifier, network and coordinates. The [feature dictionary](../FEATURES.md) describes the 36 inputs before imputation:

| Feature block | Inputs | What it describes |
|---|---:|---|
| Episode movement and geometry | 19 | Center distances, minimum circle separation, overlaps, timing, implied speeds, radius and neighboring support |
| Cell context | 8 | Indoor and cell-type context, including changes within or between episodes |
| Cell-context unknown flags | 8 | Which of those context values are unavailable |
| `is_first_record_of_episode` | 1 | Whether this is the first record in its episode, in original file order |

The 35 episode features are shared by records within an episode. With those alone, HGB gives those records the same score. The extra flag lets the model score the incoming transition’s endpoint differently from later records, but it does not distinguish one later record from another in the same episode. The flag is computed without using the reference labels. Some other features use the following episode, so this is an **offline filter**, not a model that can necessarily decide at record arrival.

The pipeline fits a median imputer on training rows only. It adds indicators for columns with missing values during fitting and preserves all-missing feature columns. These learned indicators are separate from the eight explicit cell-context unknown flags. Although scikit-learn’s HGB can handle missing numerical values natively, this project uses the imputation pipeline and does not apply the KNN scaler. See [ModelFactory](../../src/trajectory_cleanup/models.py).

## Exact configuration and decision rule

The saved run used scikit-learn 1.9.1. The [comparison runner](../../src/model_comparisons/optimal_v3.py) reads the estimator settings from [`configs/truth_v5.json`](../../configs/truth_v5.json). It reuses that configuration’s model parameters, **not** Truth v5 labels or its input population.

| Setting | Value | Effect |
|---|---:|---|
| `loss` | `log_loss` (estimator default) | Objective that the boosted classifier minimizes |
| `max_bins` | 255 (estimator default) | Upper limit on the number of bins for non-missing values per feature |
| `max_iter` | 100 | Boosting iterations; one tree per iteration for binary classification |
| `learning_rate` | 0.07 | Shrinks each new tree’s contribution |
| `max_leaf_nodes` | 31 | Limits each tree’s complexity |
| `min_samples_leaf` | 20 | Prevents leaves based on very few rows |
| `l2_regularization` | 1 | Shrinks leaf updates, especially where there is weak support |
| `class_weight` | `balanced` | Upweights the rarer class during fitting |
| `early_stopping` | `false` | Does not stop on an internal validation score |
| `random_state` | 42 | Seed supplied by the model factory |

The model flags a record when its score is **at or above** the chosen cutoff. The cutoff is separate from the boosting loss: fitting minimizes weighted log loss, while cutoff selection maximizes F1. For each of five outer trajectory-held-out folds, two inner trajectory-grouped folds score the outer training rows. The runner tests cutoffs from 0.025 to 0.975 in steps of 0.025 and breaks F1 ties in favor of the higher cutoff. Model fitting uses final v3 labels on training rows; threshold selection scores only validation rows that pass the run’s label-provenance filter. That filter includes records tagged `manual_v2` and eligible additional v3 interface marks. The latter cannot be separated into hand-only and rule-assisted marks by the saved provenance. Neither fitting nor cutoff selection sees the outer test trajectories. The reported evaluation below uses **all held-out rows**, not that tuning subset.

## Held-out results against final Truth v3

Across **449,045 application-filtered records from 23 trajectories**, HGB flagged **4,316** of the **10,095** v3-suspicious records, missed **5,779**, and flagged **413** records that v3 marked for retention. It left **438,537** v3-accepted records unflagged. That is **91.27% precision, 42.75% recall and 58.23% F1**. Retention was **98.95% of records**, and **99.98% of occupied 15-minute windows** still contained a record. Retention does not establish that the remaining locations are correct.

| Outer fold | Selected cutoff | V3-suspicious records detected | V3-suspicious records missed | ROC AUC within fold |
|---|---:|---:|---:|---:|
| 1 | 0.975 | 1,573 | 5,457 | 0.676 |
| 2 | 0.950 | 777 | 30 | 0.999 |
| 3 | 0.925 | 911 | 128 | 0.996 |
| 4 | 0.900 | 442 | 96 | 0.995 |
| 5 | 0.950 | 613 | 68 | 0.997 |

HGB had the highest F1 at the tested decision thresholds, but its **pooled ROC AUC was 0.541**, below KNN’s **0.724**. The pooled curve compares scores from different fold models on one scale; it is not the average of the fold AUCs. The F1 instead evaluates the decisions made at each fold’s selected cutoff. Fold 1 contained most of the suspicious records and accounted for most misses, so the other folds’ high AUCs should not be read as consistent performance across trajectories.

## Reproduction and limits

The recorded cutoffs come from `model_run/hist_gradient_boosting_predictions.npz`; the counts and AUCs come from `results/agreement_metrics.csv` (`out_of_fold`, `all_labels`) in the saved selected-feature run. See the [reproduction guide](../reproduce.md#selected-truth-v3-feature-set-comparison). The full-fit bundle uses a cutoff of **0.950**; its predictions on the same training trajectories are in-sample, not the held-out results above.

Final v3 is a labeling reference, not verified device positions. Feature selection used these trajectories, so the results do not prove that the first-record flag caused an improvement or will improve filtering on new data. To isolate its effect, compare 35 vs. 36 features on identical records and folds with the same tuning protocol. Before operational use, test new partner-reviewed traces and agree on how to trade off missed suspicious records, false removals and time-window coverage.
