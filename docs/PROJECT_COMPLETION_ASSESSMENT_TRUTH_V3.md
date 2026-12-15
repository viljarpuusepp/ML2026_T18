# Project completion assessment using Truth v3 manual labels

**T18.P9 — Improving trajectory data in mobile networks**
**Assessment date:** 11 December 2026; updated 15 December 2026
**Scope:** Alternative to the [project completion assessment](PROJECT_COMPLETION_ASSESSMENT.md). Direct manual Truth v3 decisions are the primary reference for judging which records each method removes.

The team substantially completed the research task. On the manual reference, the v3-trained Histogram Gradient Boosting model removed **2,114 manually accepted records**, compared with **103,942** for the ReachU baseline. It also found fewer manually flagged records, **1,813 versus 3,022**. The project therefore demonstrated a more selective filter that preserves substantially more observations, with lower recall at the tested threshold. Ibrahim’s subsequent first-record feature improved manual-label F1 to **40.41%**, and the simple-filter study delivered an order-free SQL prototype with full occupied 15-minute coverage on these inputs. Those additional deliverables strengthen the project completion assessment. Independent physical validation and production database testing remain open.

## Evidence and scope

The main comparison uses the 23 newer, application-filtered v3 trajectories. The first dataset is excluded from this ensemble experiment. There are **449,045 input records**, of which **362,608 have direct manual decisions**, including **7,156 marked suspicious**. The accuracy measures below use those direct manual decisions. Model fitting also used inferred and rule-derived v3 labels, and thresholds were selected against direct manual labels within the training portion of each fold. Five outer folds held out whole trajectories. Because the project lacks verified device positions, the metrics measure agreement with human review. See the saved project report `truth_v3_ensemble_experiment/SUMMARY.md` and the [v3 label provenance](model_comparisons/truth_v3_model_comparison.md).

## Assessment against the original plan

| Objective | Status | Findings |
|---|---|---|
| Prepare and label multi-device data | **Met for research** | The team assembled versioned trajectory data and tracked the origin of each label. The direct-manual subset provides a separate reference for this assessment. [v3 label provenance](model_comparisons/truth_v3_model_comparison.md) |
| Engineer and assess useful movement features | **Met** | Ibrahim’s grouped feature-selection experiment showed 17 features match the 35-feature model closely (32.54% versus 32.72% F1). Adding the first-record-of-episode indicator reached 40.41% F1, 83.25% precision and 26.68% recall. The simpler circle non-overlap rule achieved 76% precision and 27% recall. [Feature experiments](#latest-feature-and-rule-experiments) |
| Validate on held-out trajectories and compare against ReachU | **Met within the study** | Original and later feature-set models used held-out trajectories and training-only thresholds. The separate simple-filter study reproduces its label agreement, extreme-speed and coverage diagnostics on the 23 trajectories, but the choice of those rules used that same population. A final independent test remains open. [Latest experiments](#latest-feature-and-rule-experiments) |
| Improve on the partner’s filter | **Met in research; operational validation open** | Original supervised models improved F1 and reduced false removals relative to ReachU, and the later 36-feature variant achieved 40.41% F1 versus 5.30% for ReachU. The away-and-back rule left 102 extreme-speed transitions versus 808 for ReachU while removing 1.54% versus 30.27% of records. Manual-label recall remains limited and neither experiment proves physical accuracy. |
| Translate findings into a query and support unordered data | **Met at prototype level; deployment open** | The first-dataset attribute SQL and later order-free majority-overlap query are implemented. The latter matched Python on all 449,045 records despite shuffled input, preserved 100% of occupied 15-minute windows and removed 0.66% of records. ReachU database execution and production cost remain unverified. [SQL prototype](../models/feature_engineering_v3/README.md) |
| Examine sampling and preserve observations | **Met as analysis and observed 15-minute prototype; 10-second/production guarantee open** | Tree models retained observations in nearly all occupied 15-minute bins. The later away-and-back and majority-overlap filters retained every one of the 11,619 occupied 15-minute bins in the filtered v3 inputs. This is coverage of recorded timestamps, not verification of correct measurements or of empty input windows. [Coverage](#coverage-on-the-full-v3-input) and [later experiments](#latest-feature-and-rule-experiments) |

The [overall assessment](PROJECT_COMPLETION_ASSESSMENT.md#additional-experiments-and-deliverables) also documents the Trace tracker, reusable pipeline, and Hidden Markov Model experiment. The HMM was evaluated against Truth v5, so it is outside this direct-manual comparison. [HMM results](HMM_RESULTS.md)

## Agreement with direct manual v3 decisions

| Method | Precision | Recall | F1 | False removals |
|---|---:|---:|---:|---:|
| ReachU baseline | 2.83% | 42.23% | 5.30% | 103,942 |
| Truth v1 rules | 28.65% | 44.19% | **34.76%** | 7,876 |
| KNN | 24.51% | 25.77% | 25.12% | 5,679 |
| Isolation Forest | 2.41% | 49.78% | 4.59% | 144,331 |
| Rare cluster | 1.61% | 28.47% | 3.05% | 124,251 |
| Random Forest | 40.44% | 24.93% | 30.85% | 2,627 |
| Histogram Gradient Boosting | 46.17% | 25.34% | 32.72% | 2,114 |
| Either tree model | 40.48% | 27.00% | 32.39% | 2,841 |
| Both tree models | 46.70% | 23.27% | 31.06% | 1,900 |

False removals are records flagged by a method that the manual reference marked for retention. The baseline uses the missing cell-update flag and non-`ims` APN rule on the already application-filtered input. One trajectory contained about **77%** of manually flagged records. Histogram Gradient Boosting found **6.79%** of them on that trajectory and **87.84%** on the others combined. A pooled score alone conceals this difference. Source: `truth_v3_ensemble_experiment/SUMMARY.md`.

KNN had the highest ROC AUC among the four scored methods in the full v3 comparison (0.723). On the direct manual subset its ROC AUC was 0.624 and its F1 was 25.12% at the saved fold-specific thresholds. KNN came from the earlier v3 run that included the first dataset in its training and validation pool. Its results here are restricted to the same 23 newer trajectories and matched by trajectory and step. Its folds differ from the tree experiment's. [Earlier v3 run](summaries/truth_v3_COMAPRISON_SUMMARY.md)

Isolation Forest found 49.78% of manually flagged records, but it also removed 144,331 manually accepted records. Its ROC AUC was 0.576 on the manual subset and 0.485 on the full v3 label set. Like KNN, its saved held-out predictions come from the earlier v3 run and are matched to the same 23 newer trajectories.

Rare clustering detected 28.47% of manually flagged records, with 1.61% precision. It flagged 124,251 manually accepted records. The rarity rule yields a binary decision for each cluster, so the chart shows a single operating point without an ROC AUC. The decisions come from the earlier v3 run and are matched to the same 23 newer trajectories.

## ROC comparison

![Truth v3 ROC comparison across nine trajectory filters](figures/truth_v3_all_models_roc.png)

This comparison uses all 449,045 v3-labeled records, including inferred and rule-derived labels. The report's precision, recall and F1 table uses only the 362,608 direct manual decisions. The chart pools held-out predictions from two experiments with different fold assignments.

## Latest feature and rule experiments

The 17-feature Histogram Gradient Boosting model retained nearly the same direct-manual F1 as the 35-feature baseline (32.54% versus 32.72%). Adding a first-record-of-episode feature improved F1 to **40.41%** with precision 83.25% and recall 26.68%. This separate feature-set study used grouped held-out trajectories and training-only threshold selection. Its feature choice needs validation on a new population.

In Ibrahim's simple-filter experiment on all 449,045 v3 inputs, the away-and-back filter removed 1.54% of records, preserved all occupied 15-minute windows and left 102 extreme transitions (>1,000 km/h using minimum circle separation), versus 808 for ReachU. The order-free majority-overlap SQL filter removed 0.66%, also preserved every occupied window and left 1,106 extreme transitions. Their direct-manual F1 scores were 19.31% and 16.07%, respectively, so useful geometric cleanup does not necessarily mean stronger agreement with manual labels. The rules were chosen on these trajectories; independent partner testing remains necessary.

See the [full feature and filtering comparison](PROJECT_COMPLETION_ASSESSMENT.md#later-feature-selection-and-simple-filter-experiments-15-december-2026) and [Ibrahim's underlying experiment](../models/feature_engineering_v3/README.md).

## Computation time and processing cost

Runtime was also considered when comparing filters. In the [earlier processing benchmark](PROJECT_COMPLETION_ASSESSMENT.md#computation-time-and-processing-cost), ReachU processed the full batch in **3.05 seconds**, rare clustering in **5.42 seconds**, Isolation Forest in **7.10 seconds**, Truth v1 in **73.41 seconds**, and KNN in **142.45 seconds**, with model loading timed separately. That benchmark used an earlier run and feature set. It gives context for the filtering trade-offs, while prediction cost for the v3 tree ensembles and ReachU's database workload remains unmeasured by that benchmark.

## Coverage on the full v3 input

Coverage uses all 449,045 input records because it measures how many observed time windows would be left without a record after filtering. Fixed UTC windows are counted separately for each trajectory. Input-empty windows are excluded. Results depend on the recorded timestamps, and a retained observation can still have an uncertain location.

| Decision source | 10-second windows with a retained record | 15-minute windows with a retained record |
|---|---:|---:|
| ReachU baseline | 92.11% | 93.70% |
| Truth v1 rules | 97.29% | 97.81% |
| KNN | 98.34% | 98.92% |
| Isolation Forest | 55.78% | 51.01% |
| Rare cluster | 64.16% | 63.50% |
| Random Forest | 99.43% | 99.99% |
| Histogram Gradient Boosting | 99.40% | 99.98% |
| Truth v3 reference decisions | 98.45% | 98.84% |

There were **127,274 occupied 10-second windows** and **11,619 occupied 15-minute windows**. At the 15-minute resolution, Random Forest emptied **1** occupied window, Histogram Gradient Boosting **2**, and ReachU **732**. The KNN, Isolation Forest and rare clustering results were computed from the earlier v3 run's held-out predictions on the same input rows. The other model and baseline counts were calculated using the saved v3 ensemble decisions in `truth_v3_ensemble_experiment/model_run/oof_predictions.npz` and the original timestamps under that run's `dataset/sources`.

Conservative filtering and complete coverage of observed 15-minute windows have now been demonstrated in the separate rule experiment. The remaining question is whether these rules generalize to new traces, recover more manually confirmed jumps (particularly long suspicious blocks), and satisfy the actual production database and ordering requirements. A separate partner-reviewed set and an agreed error trade-off would make that decision testable.

## Team contributions

See [Viljar’s contribution and evidence](../contributions/viljar.md) and [team contributions](../contributions/CONTRIBUTIONS.md). The [AI disclosure](../contributions/AI_DISCLOSURE.md) documents AI assistance.
