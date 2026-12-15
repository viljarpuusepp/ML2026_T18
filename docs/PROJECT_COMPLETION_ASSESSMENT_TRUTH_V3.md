# Project completion assessment using final Truth v3 labels

**T18.P9 — Improving trajectory data in mobile networks**

**Assessment date:** 11 December 2026; updated 15 December 2026

**Scope:** All label-agreement results in this assessment use the final Truth v3 decisions on the full comparison population. See also the [overall project completion assessment](PROJECT_COMPLETION_ASSESSMENT.md).

The team substantially completed the research task. In the 36-feature comparison, Histogram Gradient Boosting (HGB) flagged **413 records that final Truth v3 marked for retention**, compared with **131,768** for the ReachU baseline. It also detected more v3-suspicious records (**4,316 versus 4,143**), achieving **91.27% precision, 42.75% recall and 58.23% F1**. The simple-filter study also delivered an order-free SQL prototype that preserved every occupied 15-minute window on these inputs. Independent physical validation and production database testing remain open.

## Evidence and scope

The comparison covers **449,045 application-filtered records** across **23 newer trajectories**, including **10,095 marked suspicious** in final Truth v3. The first dataset is excluded. Final Truth v3 includes carried-forward decisions and additional v3 marks made through the interface, where both rule-assisted and hand-marked findings were recorded. It is not a hand-only reference or verified physical ground truth. See the [v3 label provenance](model_comparisons/truth_v3_model_comparison.md).

Five outer folds held out whole trajectories. Supervised models were fitted to v3 labels on training trajectories; thresholds were selected within the training folds using the experiment’s label-provenance filter. That filter was not applied to the reported evaluation: the table and ROC chart both use all 449,045 records and their final v3 labels. Feature selection used these trajectories, so this is not an independent test of model selection. See the [selected-feature run summary](summaries/truth_v3_OPTIMAL_FEATURES_SUMMARY.md) for run details, the [model guide](models/MODEL_GUIDE.md) for model definitions, and the [HGB explanation](models/HISTOGRAM_GRADIENT_BOOSTING_EXPLAINED.md) for its training, cutoffs and fold-level results.

## Assessment against the original plan

| Objective | Status | Findings |
|---|---|---|
| Prepare and label multi-device data | **Met for research** | The team assembled versioned trajectory data. The assessment uses final Truth v3 as a single reference. |
| Engineer and assess useful movement features | **Met** | The supervised comparison adds a first-record-of-episode indicator to the 35 existing features, allowing scores to differ within an episode. This comparison does not isolate the effect of that feature against final Truth v3. |
| Validate on held-out trajectories and compare against ReachU | **Met within the study** | The model comparison used common held-out trajectory folds and training-only threshold selection. A final independent test remains open. |
| Improve on the partner’s filter | **Met in research; operational validation open** | HGB reached 58.23% F1 versus 5.68% for ReachU, with fewer false removals relative to final v3. In a separate geometric check, the away-and-back rule left 102 extreme-speed transitions versus 808 for ReachU. Neither comparison proves physical accuracy. |
| Translate findings into a query and support unordered data | **Met at prototype level; deployment open** | The order-free majority-overlap query matched Python on all 449,045 records despite shuffled input. ReachU database execution and production cost remain unverified. [SQL prototype](../models/feature_engineering_v3/README.md) |
| Examine sampling and preserve observations | **Met for observed 15-minute windows; 10-second and production guarantees open** | The away-and-back and majority-overlap rules preserved all 11,619 occupied 15-minute windows in the filtered input. This measures coverage of observed timestamps, not the accuracy of retained positions. [Coverage](#coverage-on-the-full-v3-input) |

## Agreement with final Truth v3

KNN, Random Forest and HGB use 36 record features. Rare clustering uses 35 episode features, and Isolation Forest uses eight. Truth v1 and ReachU are filter baselines evaluated against final Truth v3, not alternative references in this table.

| Method | Precision | Recall | F1 | Suspicious records detected | False removals | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| ReachU baseline | 3.05% | 41.04% | 5.68% | 4,143 | 131,768 | — |
| Truth v1 rules | 40.72% | **53.60%** | 46.28% | 5,411 | 7,876 | — |
| Rare cluster | 3.95% | 47.84% | 7.29% | 4,829 | 117,542 | — |
| Isolation Forest | 1.98% | 38.51% | 3.77% | 3,888 | 192,339 | 0.493 |
| KNN | 53.65% | 40.52% | 46.17% | 4,090 | 3,534 | **0.724** |
| Random Forest | 89.88% | 41.88% | 57.14% | 4,228 | 476 | 0.603 |
| Histogram Gradient Boosting | 91.27% | 42.75% | **58.23%** | 4,316 | 413 | 0.541 |
| RF or HGB (OR) | 88.24% | 43.02% | 57.84% | 4,343 | 579 | — |
| RF and HGB (AND) | **93.13%** | 41.61% | 57.52% | 4,201 | 310 | — |

“False removals” are records flagged by a method that final v3 marked for retention. At the tested thresholds, HGB achieved the highest F1, while requiring both RF and HGB to flag a record gave the highest precision and fewest false removals, at lower recall. Truth v1 caught the most v3-suspicious records but made more false removals than either tree model. Even the highest-recall method missed a substantial share of v3-suspicious records.

## ROC comparison

![Truth v3 ROC comparison with selected features](figures/truth_v3_optimal_features_roc.png)

The chart uses the same final Truth v3 labels as the table. Curves sweep pooled held-out scores; markers show the actual fold-specific decisions or binary rules. KNN has the highest ROC AUC, while HGB has the highest F1 at the tested thresholds. The OR and AND ensembles combine only RF and HGB flags; Isolation Forest is standalone. Methods without continuous scores have operating points, not ROC AUCs. A [transparent PNG](figures/truth_v3_optimal_features_roc_transparent.png) is available for presentations.

## Retained trajectories in Trace

These screenshots compare the original track with the retained-record views for trajectory `e_6621_SC_1_128` on **20 October 2026 (UTC)**. The ReachU view is the same baseline screenshot used in the [overall assessment](PROJECT_COMPLETION_ASSESSMENT.md#retained-trajectories-in-trace). The arcs connect observations in file order; they are not verified travel paths. Trace’s point jitter is visual only, and the screenshots illustrate one day rather than the full held-out evaluation.

**Original track — before the displayed filters**

![Original track for trajectory e_6621_SC_1_128 on 20 October 2026, shown in Trace](figures/e_6621_SC_1_128_hist_gradient_boosting_labeled_hist_gradient_boosting_retained_2026-10-20_original.png)

**ReachU baseline**

![Trace view of the records retained by the ReachU baseline](figures/e_6621_SC_1_128_reachu_labeled_reachu_retained_2026-10-20_retained.png)

**Histogram Gradient Boosting (HGB), v3**

![Trace view of the records retained by the Truth v3 HGB model](figures/e_6621_SC_1_128_hist_gradient_boosting_labeled_hist_gradient_boosting_retained_2026-10-20_retained_v3.png)

**K-nearest neighbors (KNN), v3**

![Trace view of the records retained by the Truth v3 KNN model](figures/e_6621_SC_1_128_knn_labeled_knn_retained_2026-10-20_retained%20v3.png)

## Simple-filter experiments

On the same 449,045 inputs, the away-and-back rule removed 1.54% of records and left 102 extreme transitions (>1,000 km/h using minimum circle separation), versus 808 for ReachU. The order-free majority-overlap SQL filter removed 0.66% and left 1,106 extreme transitions. Both preserved every occupied 15-minute window. These are geometry and coverage results, not estimates of agreement with final v3. The rules were chosen on these trajectories; independent partner testing remains necessary. See [Ibrahim’s experiment](../models/feature_engineering_v3/README.md).

## Computation time and processing cost

The [earlier processing benchmark](PROJECT_COMPLETION_ASSESSMENT.md#computation-time-and-processing-cost) provides runtime context for earlier configurations. It does not measure inference cost for this comparison’s 36-feature tree models or execution cost in ReachU’s production database.

## Coverage on the full v3 input

Coverage measures how many originally occupied time windows still contain at least one record after filtering. Fixed UTC windows are counted separately for each trajectory; input-empty windows are excluded. A retained observation can still have an uncertain location.

| Decision source | 10-second windows with a retained record | 15-minute windows with a retained record |
|---|---:|---:|
| ReachU baseline | 92.11% | 93.70% |
| Truth v1 rules | 97.29% | 97.81% |
| Rare cluster | 71.78% | 71.79% |
| Isolation Forest | 55.42% | 51.10% |
| KNN | 98.90% | 99.35% |
| Random Forest | 99.65% | 99.99% |
| Histogram Gradient Boosting | 99.62% | 99.98% |
| RF or HGB (OR) | 99.58% | 99.98% |
| RF and HGB (AND) | 99.68% | 99.99% |

There were **127,274 occupied 10-second windows** and **11,619 occupied 15-minute windows**. This table uses the same held-out comparison decisions as the agreement table. Full-fit predictions on these trajectories are in-sample and should not be substituted for them.

The remaining question is whether these filters generalize to new traces and meet the production database and ordering requirements. A separate partner-reviewed set and an agreed trade-off between missed anomalies and false removals would make that decision testable.

## Team contributions

See [Viljar’s contribution and evidence](../contributions/viljar.md) and [team contributions](../contributions/CONTRIBUTIONS.md). The [AI disclosure](../contributions/AI_DISCLOSURE.md) documents AI assistance.
