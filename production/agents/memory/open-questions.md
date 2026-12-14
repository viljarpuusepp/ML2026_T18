# Open questions

Recorded 2026-11-23; these questions are proposed follow-ups, not approved tasks or conclusions. See [context](context.md), [findings](findings.md) and linked source reports before investigation.

- **Reference labels:** What independent physical ground truth or review protocol can validate the v3/v4/v5 decisions? The [v5 summary](../../../docs/summaries/truth_v5_COMPARISON_SUMMARY.md) reports large reference-dependent differences.
- **Model selection:** Which tradeoff among suspicious-label recall, precision, retained-record volume and coverage is acceptable? Existing [v5 results](../../../docs/summaries/truth_v5_COMPARISON_SUMMARY.md) do not define an agreed operating target.
- **Temporal validity:** How should delayed or wrong timestamps and uncertain cell coverage be evaluated, and is a reliable ten-second correctness requirement feasible? See the [feature dictionary](../../../docs/FEATURES.md).
- **Generalization:** Can a new independent journey or untouched evaluation population test the selected workflow, given prior model selection on existing trajectories? See the [v5 methodology](../../../docs/model_comparisons/truth_v5_model_comparison.md).
- **V4 transition semantics:** What does the separate transition `label=1` mean? The [earlier v4 README](../../../docs/model_comparisons/teammate_v4_unsupervised.md) does not establish it.
- **Portability and ownership:** Where should shared input data and model artifacts live for teammates, and who owns review and retention decisions? The [pipeline guide](../../../docs/README_REFACTOR.md) uses local external paths; shared memory does not grant permission to publish data.
- **Historical documentation:** Which old instructions and radius assumptions should be retired or updated? [Historical v1](<../../../docs/labels/GROUND_TRUTH_v1.md>) and the [current adapter](../../../src/trajectory_cleanup/features.py) describe different radius behavior.
