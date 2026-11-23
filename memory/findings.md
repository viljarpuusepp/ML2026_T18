# Findings and reusable lessons

Recorded 2026-11-23; underlying event dates and authors are unknown unless the source says otherwise. **Confirmed** means the cited material supports the claim within the stated scope.

## Label agreement is reference-dependent

- **Status:** Confirmed as reported. **Evidence:** In the same v5 comparison, histogram boosting F1 is 88.14% against all v5 labels but 4.16% against the separate v3 direct-manual reference on a subset. These use different references and populations. **Source:** [v5 summary](../truth_v5_model_comparison/SUMMARY.md). **Implication:** Do not describe either number as physical accuracy or compare them as an ordinary before/after test.

## Episode rarity is not record rarity

- **Status:** Confirmed for the documented unsupervised implementation. **Evidence:** The v4 run applies rarity to training episodes, while different episode sizes and held-out trajectories can produce a much larger removed share of records. **Sources:** [v4 methodology](../docs/teammate_v4_unsupervised/README.md), [v4 summary](../teammate_v4_unsupervised/SUMMARY.md). **Implication:** Evaluate record retention and time coverage alongside recall.

## Retained rows and original jumps are different objects

- **Status:** Confirmed as documented for the historical rare-cluster output. **Evidence:** Connecting retained records can bridge removed observations; this can create a displayed connection that was not an original adjacent jump. **Source:** [rare-cluster results](<../Unsupervised models/RARE_CLUSTER_RESULTS_REPORT.md>). **Implication:** State whether a comparison uses original adjacent jumps or a reconnected retained sequence.

## Radius, timing and reference caveats

- **Status:** Confirmed as documented implementation and limitations. **Evidence:** Current shared features use supplied outer radii and circular overlap bounds; timestamps can be delayed or wrong, and coverage counts on observed ten-second bins do not prove a correct position. **Sources:** [features](../docs/FEATURES.md), [v5 summary](../truth_v5_model_comparison/SUMMARY.md). **Implication:** Do not treat high implied speed alone or nominal coverage as ground truth.

## Historical label-semantics note needs context

- **Status:** Confirmed documentation discrepancy. **Evidence:** An earlier [v4 unsupervised README](../docs/teammate_v4_unsupervised/README.md) says the meaning of `label=1` was not yet confirmed, whereas the later [v5 label README](<../docs/Gound truth/Labeled v5/README.md>) uses v4 pattern `label=1` as a suspicious decision. **Implication:** Treat the former as a historical caveat; distinguish pattern and transition labels and do not infer semantics for the latter.
