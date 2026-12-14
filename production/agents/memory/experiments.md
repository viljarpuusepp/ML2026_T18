# Experiment index

Each result is tied to its population, reference and split; results from different rows are not directly interchangeable. **Positive** means a reference or model flags a record as suspicious. Experiment dates and authors are unknown unless stated. Recorded here: 2026-11-23.

## Metrics for future experiments

- **Date:** 2026-11-23. **Status:** Confirmed project request, implemented in the configurable training pipelines. **Source:** [pipeline guide](../../../docs/README_REFACTOR.md), [code](../../../src/trajectory_cleanup/pipelines.py). Report ROC AUC and average precision using continuous suspiciousness scores alongside precision, recall, F1 and retention. Include the reference population, positive class, score direction and split. Average precision is not trapezoidal PR AUC and depends on label prevalence. Mark both ranking metrics undefined for hard-label-only methods and single-class evaluation populations; do not fabricate values. Pooled out-of-fold scores can be affected by different score scales across fold models. Full-fit metrics on training records are in-sample. Historical tables below remain unchanged.

## V5 model comparison

- **Status:** Confirmed as a reported experiment, not verified physical accuracy. **Population:** 535,572 records, 23 newer trajectories, no application filter, first dataset excluded. **Reference:** combined v5 decisions, including pattern- and rule-derived labels. **Evaluation:** five trajectory-held-out folds; grouped training-only inner threshold selection for supervised methods; model choices informed by prior experiments. **Sources:** [v5 summary](../../../docs/summaries/truth_v5_COMPARISON_SUMMARY.md), [v5 methodology](../../../docs/model_comparisons/truth_v5_model_comparison.md), [metrics CSV](../../../artifacts/originals/truth_v5_model_comparison/results/agreement_metrics.csv).

| Method | Precision | Recall | F1 | Retention |
| --- | ---: | ---: | ---: | ---: |
| Rare cluster | 15.21% | 14.85% | 15.03% | 64.60% |
| Isolation Forest | 6.85% | 7.42% | 7.13% | 60.70% |
| KNN | 78.98% | 87.00% | 82.80% | 60.05% |
| Random forest | 86.55% | 89.20% | 87.85% | 62.63% |
| Histogram gradient boosting | 87.08% | 89.22% | 88.14% | 62.85% |
| Either tree flags | 85.91% | 90.13% | 87.97% | 61.96% |
| Both trees flag | 87.76% | 88.29% | 88.02% | 63.52% |
| Truth v1 rule | 58.77% | 9.72% | 16.69% | 94.00% |
| ReachU attribute rule | 39.95% | 42.53% | 41.20% | 61.39% |

The same report separately evaluates the original v3 direct-manual decisions on 362,608 matched records; histogram boosting F1 is 4.16% on that different reference and subset. Labels can disagree, and these comparisons do not establish which label is physically correct. V5 has 344 mixed-label episodes; an episode-level classifier must disagree with at least 1,317 record labels, per the report. Full-fit training-record metrics are in-sample.

## V3 filtered comparison

- **Status:** Confirmed as a historical reported experiment. **Population:** 455,740 filtered records in 24 trajectories; the direct-manual evaluation is a subset. **Source:** [v3 summary](../../../docs/summaries/truth_v3_COMAPRISON_SUMMARY.md). **Result:** On the direct-manual subset, KNN precision 24.43%, recall 26.22%, F1 25.29%; Truth v1 F1 34.25%. V3 and v5 references, populations and preprocessing differ; do not interpret score changes as the effect of one variable without a controlled comparison.

## First-dataset rare clustering

- **Status:** Confirmed as a historical reported experiment with selection caveat. **Source:** [rare-cluster results](<../../../docs/reports/RARE_CLUSTER_RESULTS_REPORT.md>) and [analysis notebook](<../../../notebooks/Data_track1_rare_cluster.ipynb>). **Population:** 15,875 records; later time block 4,741 records. **Reported:** 53/55 suspicious flagged in that block, recall 96.36%, precision 20.38%. The same holdout informed rule selection; this is not a final independent estimate. The 5% cutoff is per training-episode cluster, not a 5% record-removal guarantee.

## V4 KNN preset

- **Status:** Confirmed configuration; experiment result not yet evidenced by a checked-in report. **Source:** [v4 KNN config](../../../configs/truth_v4_knn.json), [pipeline guide](../../../docs/README_REFACTOR.md). This preset targets v4 pattern labels with KNN and five grouped outer folds. Record results here only after linking an appropriate durable, shareable run report and its provenance.

## Supervised HMM against v5

- **Date:** 2026-11-24. **Status:** Confirmed local experiment, not a production selection or verified physical accuracy. **Source:** [HMM results and validation](../../../docs/HMM_RESULTS.md), [method and commands](../../../docs/HMM_EXPERIMENT.md), [config](../../../configs/truth_v5_hmm.json). **Population:** 535,572 records in the same 23 newer v5 trajectories, no application filter; five trajectory-held-out folds with two grouped inner folds for thresholds. **Results:** HMM posterior precision 67.20%, recall 33.31%, F1 44.54%, ROC AUC 0.8681 and average precision 0.6865. Viterbi F1 42.21%; the same Gaussian emission model without transitions achieved F1 68.94%. Historical v5 KNN F1 was 82.80%; the 23 input hashes and outer test groups matched. Thresholds varied by fold, and all outcomes measure agreement with v5 reference decisions. Repeated records and the Gaussian independence assumption may affect transition/emission behavior; their causal role is unverified. Full-fit results on the same trajectories are in-sample.

## Feature groups and circle-overlap rule on v3 hand labels

- **Date:** 2026-11-22. **Author:** Ibrahim. **Status:** Confirmed local experiment; the rule was chosen after looking at this data, so it is not an independent test. **Source:** [feature test README](../../../models/feature_engineering_v3/README.md), [metrics](../../../models/feature_engineering_v3/results/metrics.csv), [code](../../../models/feature_engineering_v3/evaluate.py). **Population:** 362,608 v3 direct hand-labelled records (7,156 suspicious) in 23 trajectories; Truth v1 fill-in and inferred duplicate labels excluded. **Evaluation:** five trajectory-held-out folds balanced by positives, inner grouped thresholds, device-balanced weights. **Results:** the untrained rule "circle does not overlap the previous record's circle" has precision 0.76, recall 0.27, F1 0.40 (0.84 without e_6621), flagging 0.7%; a depth-3 tree gives the same F1. Own-value-only and unsorted time-window models reach F1 0.06 and 0.07. Excursion features did not improve held-out scores. e_6621 holds 77% of the positives; all methods find about 5-7% of them.

## Circle-overlap rule against v3, v4 pattern and v5 labels

- **Date:** 2026-12-06. **Author:** Ibrahim. **Status:** Confirmed local experiment, no training. **Source:** [feature test README](../../../models/feature_engineering_v3/README.md), [metrics](../../../models/feature_engineering_v3/results/cross_reference_metrics.csv), [code](../../../models/feature_engineering_v3/cross_reference.py). **Population:** 535,572 records in the 23 v5 trajectories. **Results:** against v4 pattern and v5, the overlap rules have precision 0.87-0.97 but recall 0.02-0.07; ROC AUC of separation is 0.51-0.53. 93% of v4 pattern flags (176,082 of 189,602) overlap both neighbours' circles. Computing neighbours on all records instead of v3 rows lowers precision against v3 hand labels from 0.76 to 0.52.


## Speed bound with expanded cell radii

- **Date:** 2026-12-14. **Status:** Confirmed local fixed-rule experiment, no fitting or threshold selection. **Method:** Within each trajectory, sort by recorded UTC timestamp and step; flag the ending record of an original consecutive pair if haversine distance in metres minus 1.5 times the sum of both outer radii exceeds (300/3.6) times the elapsed seconds. Keep first records and unscorable transitions; zero elapsed seconds are compared directly. **Population:** The 23 newer trajectories from the v5 experiment, using the 449,045 v3-available rows for v3 neighbours and all 535,572 rows for v4/v5 neighbours. **Source:** Saved v5 dataset/sources CSVs and label provenance described in the [v5 report](../../../docs/model_comparisons/truth_v5_model_comparison.md). **Results:** Direct v3 manual TP/FP/FN/TN = 816/86/6,340/355,366 (precision 90.47%, recall 11.40%, F1 20.25%); v5 = 5,289/389/188,915/340,979 (precision 93.15%, recall 2.72%, F1 5.29%). Full v3 reference F1 33.36%; v4 pattern F1 5.24%. Across full v3 input, 133 of 127,274 occupied 10-second windows and 1 of 11,619 occupied 15-minute windows lost all records; across full v5 input, 498 of 132,852 and 7 of 12,319 did so. No unscorable transitions beyond first records; zero-duration transitions flagged 0 (v3) and 64 (v5). The rule is conservative, with high agreement among flagged records but low recall, and cannot establish actual device position. Nominal timestamp order can differ from actual event order.

## Proposed refactor replay review (2026-12-15)

- Compared the supplied reruns against the historical archives. V2-V3, V3 and V4 old-script and refactored prepared arrays and saved predictions matched; standalone V2 decision counts and pooled CV metrics matched. V5 old-script replay was available, but the refactored V5 archive was not supplied for that independent comparison. Numeric prepared arrays matched historical ones. Historical OOF flags differed for rare clustering (470 V2-V3, 877 V3) and V5 Random Forest (3,030); V5 Histogram Gradient Boosting and KNN OOF flags matched. The cause of historical reproducibility differences remains unverified. Preserve archived metrics. See [replay validation](../../../docs/replay-validation.md).
