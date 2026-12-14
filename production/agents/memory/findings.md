# Findings and reusable lessons

Recorded 2026-11-23; underlying event dates and authors are unknown unless the source says otherwise. **Confirmed** means the cited material supports the claim within the stated scope.

## Label agreement is reference-dependent

- **Status:** Confirmed as reported. **Evidence:** In the same v5 comparison, histogram boosting F1 is 88.14% against all v5 labels but 4.16% against the separate v3 direct-manual reference on a subset. These use different references and populations. **Source:** [v5 summary](../../../docs/summaries/truth_v5_COMPARISON_SUMMARY.md). **Implication:** Do not describe either number as physical accuracy or compare them as an ordinary before/after test.

## Episode rarity is not record rarity

- **Status:** Confirmed for the documented unsupervised implementation. **Evidence:** The v4 run applies rarity to training episodes, while different episode sizes and held-out trajectories can produce a much larger removed share of records. **Sources:** [v4 methodology](../../../docs/model_comparisons/teammate_v4_unsupervised.md), [v4 summary](../../../docs/summaries/v4_SUMMARY.md). **Implication:** Evaluate record retention and time coverage alongside recall.

## Retained rows and original jumps are different objects

- **Status:** Confirmed as documented for the historical rare-cluster output. **Evidence:** Connecting retained records can bridge removed observations; this can create a displayed connection that was not an original adjacent jump. **Source:** [rare-cluster results](<../../../docs/reports/RARE_CLUSTER_RESULTS_REPORT.md>). **Implication:** State whether a comparison uses original adjacent jumps or a reconnected retained sequence.

## Radius, timing and reference caveats

- **Status:** Confirmed as documented implementation and limitations. **Evidence:** Current shared features use supplied outer radii and circular overlap bounds; timestamps can be delayed or wrong, and coverage counts on observed ten-second bins do not prove a correct position. **Sources:** [features](../../../docs/FEATURES.md), [v5 summary](../../../docs/summaries/truth_v5_COMPARISON_SUMMARY.md). **Implication:** Do not treat high implied speed alone or nominal coverage as ground truth.

## Historical label-semantics note needs context

- **Status:** Confirmed documentation discrepancy. **Evidence:** An earlier [v4 unsupervised README](../../../docs/model_comparisons/teammate_v4_unsupervised.md) says the meaning of `label=1` was not yet confirmed, whereas the later [v5 label README](<../../../docs/labels/Labeled_v5.md>) uses v4 pattern `label=1` as a suspicious decision. **Implication:** Treat the former as a historical caveat; distinguish pattern and transition labels and do not infer semantics for the latter.

## Most v4 pattern flags have overlapping circles

- **Date:** 2026-12-06. **Status:** Confirmed for the v4 pattern labels in the v5 files (a test run being replaced). **Evidence:** 176,082 of 189,602 v4 pattern flags overlap the circles of both neighbouring records. Where v3 hand labels exist, 0.9% of these are suspicious, compared with 30.4% of v4 flags whose circles are separate from a neighbour and 1.8% of records v4 does not flag. Adding "no overlap with previous or next" to v4 reduces flagged records from 35.4% to 2.5% and raises hand-label F1 from 0.04 to 0.28, about the same as the overlap rule alone. **Source:** [feature test README](../../../models/feature_engineering_v3/README.md). **Implication:** a radius check removes most v4 flags; hand labels are not physical truth and may themselves follow the overlap logic.

## Filters without record order do not transfer

- **Date:** 2026-11-22. **Status:** Confirmed on v3 hand labels, held-out trajectories. **Evidence:** own-value-only filters F1 0.06 (63% removed); unsorted time-window filters F1 0.07 (20% removed). The earlier first-sample finding that sorting is not needed did not hold on 23 trajectories. Rule C precision on direct hand labels is 0.77 with recall 0.016; an earlier 0.95 included inferred duplicate labels. **Source:** [feature test README](../../../models/feature_engineering_v3/README.md).
