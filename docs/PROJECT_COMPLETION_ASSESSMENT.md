# Project completion assessment

**T18.P9 — Improving trajectory data in mobile networks**
**Assessment date:** 11 December 2026; updated 15 December 2026
**Scope:** Original project plan, saved experiment results, and later partner feedback discussed by the team.

The team substantially completed the research task. It built labeled datasets, tested features and models across multiple trajectories, compared them with the ReachU baseline, and produced a database filtering prototype. The operational objective remains partly complete. The experiments show better agreement with some project labels, while reliable improvement in ReachU's workflow still depends on the removal policy, time coverage and input ordering.

## Assessment against the original plan

| Objective | Status | Evidence and remaining gap |
|---|---|---|
| Prepare and label trajectory data | **Met for research** | The project expanded from 15,875 records in one trajectory to 535,572 records across 23 newer trajectories in the v5 experiment. Label provenance distinguishes manual decisions, inferred duplicate decisions and rule-based labels. The plan anticipated working without GPS reference data, so actual device positions remain unverified. [Label construction and experiment population](model_comparisons/truth_v5_model_comparison.md) |
| Identify useful attributes and movement patterns | **Met** | The team tested distance, timing, cell-radius overlap, local trajectory consistency and cell context. The simple non-overlap rule reached about 76% precision and 27% recall against direct v3 manual labels. It identified a useful signal for individual jumps, with limited detection inside long suspicious runs. [Feature definitions](FEATURES.md) and [feature experiments](../models/feature_engineering_v3/README.md) |
| Evaluate on unseen data and compare with ReachU | **Met within the study** | Five outer folds held out whole trajectories. Supervised thresholds were selected within the training portion of each fold. Results include confusion counts, ROC analysis and separate false-positive and false-negative exports. Earlier experiments on these trajectories informed model and feature choices, so a separate final evaluation on new trajectories remains open. [Evaluation methodology](model_comparisons/truth_v5_model_comparison.md) and [ROC comparison](figures/truth_v5_all_models_roc.png) |
| Demonstrate an improvement over the existing filter | **Partly met** | Histogram Gradient Boosting reached 88.14% F1 against v5 compared with 41.20% for the ReachU baseline. Agreement was much lower on the direct v3 manual labels. The result demonstrates improvement for a particular reference policy and evaluation population. [Comparison results](summaries/truth_v5_COMPARISON_SUMMARY.md) |
| Translate findings into a database query and support unsorted inputs | **Partly met** | A shallow-tree SQL prototype was produced for the first dataset. Its later time block yielded 37% recall and zero observed false positives against historical v1 labels. That test used one trajectory. Record-only and unsorted time-window approaches performed poorly in the multi-trajectory experiment. The stronger contextual methods rely on ordered observations, and The later majority-in-minute SQL prototype matched its Python implementation on all v3 records without sorting; validation on ReachU’s database remains open. [Multi-trajectory evidence](../models/feature_engineering_v3/README.md) |
| Examine sampling intervals and incorporate partner feedback | **Met as an analysis, partly met as a filtering outcome** | The team measured the original 10-second target. A follow-up check measured the later 15-minute preference discussed by the team. The model with the highest v5 F1 preserved fewer occupied windows than the ReachU and Truth v1 rules. [10-second coverage and evaluation limits](summaries/truth_v5_COMPARISON_SUMMARY.md) |

## What the model comparisons establish

| Comparison | Histogram Gradient Boosting F1 | ReachU baseline F1 |
|---|---:|---:|
| v5-trained model evaluated against v5 | 88.14% | 41.20% |
| Same v5-trained predictions evaluated against matched direct v3 manual labels | 4.16% | 5.30% |
| Separate v3-trained model evaluated against direct v3 manual labels | 32.72% | 5.30% |

The v3-trained model found 25.34% of manually flagged records. V5 combines v3 decisions with v4 pattern-based removals, so high v5 agreement also reflects the model's ability to reproduce those pattern-based decisions. The ReachU comparator retains records when the cell update flag is missing and the APN is not `ims`. The v5 experiment did not apply the application-name allowlist. [v5 comparison](summaries/truth_v5_COMPARISON_SUMMARY.md) and [v3 label provenance](model_comparisons/truth_v3_model_comparison.md)

### KNN, Isolation Forest and rare clustering

The table uses the same 535,572 held-out v5 records as the main comparison.

| Method | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|
| Rare cluster | 15.21% | 14.85% | 15.03% | N/A |
| Isolation Forest | 6.85% | 7.42% | 7.13% | 0.151 |
| KNN | 78.98% | 87.00% | 82.80% | 0.915 |

KNN reached 87.00% recall and 82.80% F1 against v5, above the ReachU baseline's 41.20% F1. Both unsupervised methods had lower F1 than the baseline. The rare-cluster rule supplies a binary decision, which appears as a single point in the chart. [Held-out results](summaries/truth_v5_COMPARISON_SUMMARY.md)

## ROC comparison

![Truth v5 ROC comparison across nine trajectory filters](figures/truth_v5_all_models_roc.png)

This chart evaluates held-out results against the combined Truth v5 labels. Curves show methods with continuous scores. Points show the original decisions for all nine methods.

## Coverage and filtering trade-off

The team discussed later partner feedback favouring the removal of clearly implausible jumps while preserving at least one observation per 15-minute window where possible. The table uses fixed UTC windows per trajectory and counts windows containing at least one input record. A retained observation does not establish that its location or timestamp is correct.

| Method | Occupied 10-second windows with a retained record | Occupied 15-minute windows with a retained record |
|---|---:|---:|
| Truth v1 rule | 94.33% | 94.84% |
| ReachU baseline | 89.66% | 92.04% |
| Histogram Gradient Boosting | 64.90% | 84.66% |
| Rare cluster | 62.76% | 57.46% |
| Isolation Forest | 59.02% | 55.33% |
| KNN | 63.08% | 84.74% |

There were 132,852 occupied 10-second windows and 12,319 occupied 15-minute windows across the 23 newer v5 trajectories. The 15-minute figures were calculated from original timestamps and saved held-out decisions, using the same population as the published 10-second coverage. [v5 coverage report](summaries/truth_v5_COMPARISON_SUMMARY.md)

The project delivered evidence about which signals help detect suspicious records, how much the result changes with the labeling policy, and how much time coverage is lost. A production decision still requires an independently checked filter that meets ReachU's coverage and input ordering needs.

## Later feature-selection and simple-filter experiments (15 December 2026)

Ibrahim's grouped feature-set study compared Histogram Gradient Boosting with fewer features and with a record-level indicator for the first record of an episode. The v3 evaluation scores direct manual decisions; the v5 evaluation scores all combined labels. Both use five trajectory-held-out folds and thresholds chosen on training trajectories. The experiments informed feature selection, so a fresh independent test remains necessary.

| Feature set | Count | v3 manual F1 | v5 F1 |
|---|---:|---:|---:|
| Original team features | 35 | 32.72% | 88.14% |
| Without return gap, cell radius and indoor/cell-type context | 17 | 32.54% | 88.09% |
| Only circle gap, speed, support and episode length | 11 | 32.67% | 74.33% |
| Original features plus first record of episode | 36 | 40.41% | 88.03% |

The 17-feature model nearly matches the full model on both references; a smaller input may reduce feature construction cost, but that saving has not been benchmarked. The first-record indicator raises v3 F1 (precision 83.25%, recall 26.68%) without materially improving v5 F1. It allows decisions to differ within an episode and is consistent with manual jump-endpoint labeling. It does not resolve the low recall on difficult trajectories. Sources: [v3 feature sets](../models/feature_engineering_v3/results/feature_sets_v3.csv), [v5 feature sets](../models/feature_engineering_v3/results/feature_sets_v5.csv).

A separate simple-filter experiment uses the 449,045 application-filtered records of the 23 newer v3 trajectories, **not** the unfiltered v5 population. After filtering, it counts remaining consecutive retained transitions requiring over 1,000 km/h after subtracting both supplied radii, and the proportion of originally occupied 15-minute windows still containing a record.

| Filter | Records removed | 15-minute windows retained | Extreme jumps remaining |
|---|---:|---:|---:|
| No filter | 0.00% | 100.00% | 3,901 |
| ReachU baseline | 30.27% | 93.70% | 808 |
| Truth v1 rules | 2.96% | 97.81% | 487 |
| No overlap with prior record | 1.14% | 99.93% | 1,029 |
| 300 km/h bound, 1.5× radii | 0.47% | 99.99% | 2,449 |
| Away and back within 15 minutes | 1.54% | 100.00% | 102 |
| Majority overlap in the same minute | 0.66% | 100.00% | 1,106 |

The away-and-back filter shows a promising conservative cleanup trade-off, but needs ordering and can mistake legitimate return travel for error. The majority-in-minute filter requires no input sorting; the SQLite query matched the Python decisions on all 449,045 records, and the committed metrics were independently reproduced locally. The query has not been tested on ReachU's database. Filters were selected on these same trajectories; extreme-speed counts and coverage are diagnostics rather than physical ground truth. A flight, delayed timestamp, or incorrect radius may affect the speed diagnostic. Neither filter proves that a correct record is available in every 15-minute interval. Sources: [simple-filter metrics](../models/feature_engineering_v3/results/filter_results.csv), [methodology and SQL](../models/feature_engineering_v3/README.md).

## Computation time and processing cost

The team also compared how long filters took to apply. An earlier benchmark ran the fitted methods sequentially on **455,740 application-filtered records** on one Windows machine. The times include reading the input CSVs and building the features needed by each method. Model loading is shown separately. [Benchmark and methodology](summaries/v1_v3_COMPARISON_SUMMARY.md#runtime-and-retained-data)

| Method | Time to process all inputs | Model loading |
|---|---:|---:|
| ReachU baseline | 3.05 s | N/A |
| Rare cluster | 5.42 s | 1.68 s |
| Isolation Forest | 7.10 s | 0.08 s |
| Truth v1 | 73.41 s | N/A |
| KNN | 142.45 s | 0.04 s |

KNN took the longest to apply in this run. The Truth v1 time includes a temporary CSV write and reread. These measurements reflect the implementations tested, including their data preparation. They do not measure training time, recurring database-query cost, or prediction time for the later v3 and v5 tree models. The practical trade-off is whether the additional processing produces enough improvement in detection and coverage to justify it. A simple SQL rule remains attractive if it meets those needs on ReachU's inputs.

### Truth v5 inference benchmark

A separate sequential benchmark timed the saved full-fit v5 models on **535,572 records across 23 trajectories**. It ran on one Windows machine with four threads allowed. CSV reading and the shared 35-feature construction were measured once and charged to each method that uses them. Totals sum the applicable stages. Model loading is separate, and the benchmark excludes training and CSV export. Each decision matched its saved full-fit prediction.

| Method | CSV reading | Feature construction | Scoring and decision | Total batch time | Model loading |
|---|---:|---:|---:|---:|---:|
| ReachU baseline | 6.06 s | N/A | 0.07 s | 6.13 s | N/A |
| Histogram Gradient Boosting | 6.06 s | 9.54 s | 1.31 s | 16.91 s | 0.05 s |
| Random Forest | 6.06 s | 9.54 s | 1.38 s | 16.98 s | 0.66 s |
| KNN | 6.06 s | 9.54 s | 335.75 s | 351.35 s | 3.13 s |

Histogram Gradient Boosting and Random Forest took about 17 seconds each for the full batch. Most of the time for both trees went to reading inputs and building features. KNN took about 351 seconds, with nearly all of that time in prediction. The ReachU baseline applied its rule without constructing episode features. Production database-query cost remains unmeasured.

## Additional experiments and deliverables

- **Later partner clarification.** The original plan examined whether one observation per 10 seconds was sufficient. The later feedback discussed by the team emphasized conservative cleanup and at least one observation per 15-minute window where possible. The database-query objective was already in the original plan.
- **Hidden Markov Model (HMM).** The team tested whether modeling transitions between normal and suspicious states improved detection. On held-out Truth v5 trajectories, the HMM posterior reached **44.54% F1**. The same Gaussian emission model used independently of state transitions reached **68.94% F1**. The tested transition model therefore did not improve the decision at the selected thresholds. [HMM experiment results](HMM_RESULTS.md)
- **Trace tracker.** The team built a tool to inspect jumps, mark suspicious records, and compare retained trajectories. It supported the labeling and analysis work.
- **Reusable training and prediction pipeline.** The shared Python package and configurable runner make it easier to rerun experiments and apply fitted models to new trajectories. [Pipeline guide](README_REFACTOR.md)

## Team contributions

See [Viljar’s contribution and evidence](../contributions/viljar.md) and the [team contribution overview](../contributions/CONTRIBUTIONS.md) for attribution, including Marielin’s labeling and refactoring and Ibrahim’s feature and SQL studies. The [AI disclosure](../contributions/AI_DISCLOSURE.md) describes assistance used.

## Supporting project files outside the repository

- The original **T18.P9 project plan** supplied for this assessment.
- `attribute_filter_labeling_20261109/README.md`, `metrics_test.csv` and `sql_filter.sql` for the first-dataset SQL prototype.
- `truth_v3_ensemble_experiment/SUMMARY.md` for the separate v3-trained tree comparison.
- `transcript.txt` for the team discussion of the later partner feedback.
