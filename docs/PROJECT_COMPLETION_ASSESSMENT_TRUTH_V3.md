# Project completion assessment using Truth v3 manual labels

**T18.P9 — Improving trajectory data in mobile networks**
**Assessment date:** 11 December 2026; updated 15 December 2026
**Scope:** Alternative to the [project completion assessment](PROJECT_COMPLETION_ASSESSMENT.md). Direct manual Truth v3 decisions are the primary reference for judging which records each method removes.

The team substantially completed the research task. In the updated 36-feature comparison, Histogram Gradient Boosting (HGB) flagged **384 manually accepted records**, compared with **103,942** for the ReachU baseline, but detected fewer manually flagged records (**1,909 versus 3,022**). HGB achieved **83.25% precision, 26.68% recall and 40.41% F1**. The first-record-of-episode feature improved the earlier HGB result; the simple-filter study also delivered an order-free SQL prototype with full occupied 15-minute coverage on these inputs. Feature selection used these trajectories, so independent physical validation and production database testing remain open.

## Evidence and scope

The main comparison uses the 23 newer, application-filtered v3 trajectories. The first dataset is excluded from this ensemble experiment. There are **449,045 input records**, of which **362,608 have direct manual decisions**, including **7,156 marked suspicious**. The accuracy measures below use those direct manual decisions. Model fitting also used inferred and rule-derived v3 labels, and thresholds were selected against direct manual labels within the training portion of each fold. Five outer folds held out whole trajectories. Because the project lacks verified device positions, the metrics measure agreement with human review. The updated [comparison summary](summaries/truth_v3_OPTIMAL_FEATURES_SUMMARY.md) documents the common five-fold experiment and [model guide](models/MODEL_GUIDE.md) describes all nine methods. The 36-feature selection was demonstrated for HGB, not established as optimal for every model. See also [v3 label provenance](model_comparisons/truth_v3_model_comparison.md).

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

The updated comparison uses common held-out trajectory folds. KNN, Random Forest and HGB use 36 record features; rare clustering uses 35 episode features and Isolation Forest uses eight. Rule baselines use their historical v3 decisions. Thresholds for the supervised models were chosen within training groups. Feature selection used this same trajectory population, so these results are not an independent test of model selection. [Comparison details](summaries/truth_v3_OPTIMAL_FEATURES_SUMMARY.md)

| Method | Precision | Recall | F1 | False removals |
|---|---:|---:|---:|---:|
| ReachU baseline | 2.83% | 42.23% | 5.30% | 103,942 |
| Truth v1 rules | 28.65% | 44.19% | 34.76% | 7,876 |
| Rare cluster | 2.02% | 28.41% | 3.76% | 98,825 |
| Isolation Forest | 2.38% | 49.96% | 4.55% | 146,353 |
| KNN | 39.98% | 25.07% | 30.82% | 2,693 |
| Random Forest | 80.39% | 26.24% | 39.57% | 458 |
| Histogram Gradient Boosting | 83.25% | 26.68% | **40.41%** | 384 |
| Either tree model flags | 77.80% | 26.75% | 39.81% | 546 |
| Both tree models flag | **86.35%** | 26.17% | 40.17% | 296 |

False removals are records flagged as suspicious that the manual reference marked for retention. HGB has the highest F1; requiring both tree models has the highest precision and fewer false removals, but slightly lower recall. Both miss most manually flagged records. The ReachU baseline uses the missing cell-update flag and non-`ims` APN rule on the application-filtered input.

The earlier 35-feature HGB experiment achieved 46.17% precision, 25.34% recall and 32.72% F1, with 2,114 false removals. The first-record feature allows predictions to differ within an episode; it is a plausible explanation for the improvement, not independently established causation. Earlier KNN and unsupervised figures used different training populations and folds; they should not be mixed with the updated results. [Earlier comparison](summaries/truth_v3_COMAPRISON_SUMMARY.md)

## ROC comparison

![Truth v3 ROC comparison with selected features](figures/truth_v3_optimal_features_roc.png)

The chart uses all 449,045 Truth v3 reference labels, including inferred and rule-derived labels. Curves pool held-out scores; markers represent fold-specific decisions or binary rules. The OR and AND ensembles combine only the Random Forest (RF) and Histogram Gradient Boosting (HGB) flags; Isolation Forest is a standalone baseline. The ROC AUCs shown here use all records, whereas the precision, recall and F1 table above uses only the 362,608 records with direct manual labels. Rare clustering and the binary rules have operating points, not continuous-score ROC curves. A [transparent PNG](figures/truth_v3_optimal_features_roc_transparent.png) is available for presentations.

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
| Rare cluster | 71.78% | 71.79% |
| Isolation Forest | 55.42% | 51.10% |
| KNN | 98.90% | 99.35% |
| Random Forest | 99.65% | 99.99% |
| Histogram Gradient Boosting | 99.62% | 99.98% |
| Either tree model flags | 99.58% | 99.98% |
| Both tree models flag | 99.68% | 99.99% |

There were **127,274 occupied 10-second windows** and **11,619 occupied 15-minute windows**. These are the updated held-out comparison results; full-fit predictions are in-sample and should not be substituted for them. [Comparison summary](summaries/truth_v3_OPTIMAL_FEATURES_SUMMARY.md)

Conservative filtering and complete coverage of observed 15-minute windows have now been demonstrated in the separate rule experiment. The remaining question is whether these rules generalize to new traces, recover more manually confirmed jumps (particularly long suspicious blocks), and satisfy the actual production database and ordering requirements. A separate partner-reviewed set and an agreed error trade-off would make that decision testable.

## Team contributions

See [Viljar’s contribution and evidence](../contributions/viljar.md) and [team contributions](../contributions/CONTRIBUTIONS.md). The [AI disclosure](../contributions/AI_DISCLOSURE.md) documents AI assistance.
