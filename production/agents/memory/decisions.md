# Decisions and implementation choices

Entries describe the referenced scope, not blanket rules for all historical runs. Date is when recorded here unless the underlying source gives an event date. Author is not recorded where unknown.

## Shared memory protocol

- **Date recorded:** 2026-11-23. **Status:** Confirmed for this requested setup. **Source:** [shared instructions](../AGENTSo.md), [memory guide](README.md). **Decision and rationale:** Maintain a Git-reviewable, vendor-neutral memory index with a common agent instruction file and lightweight adapters; avoid storing personal data or raw records. **Author:** project request; initial implementation by an AI coding agent.

## V5 reference is a union, with explicit missingness

- **Date recorded:** 2026-11-23; original decision date unknown. **Status:** Confirmed as documented implementation. **Source:** [v5 label README](<../../../docs/labels/Labeled_v5.md>). **Evidence:** V3 and v4 pattern decisions are combined by OR; label-availability fields distinguish missing labels, and transition labels are excluded. **Rationale:** Preserve both sources and do not treat absent decisions as negative. The first dataset keeps its v3 label in the full v5 label assembly.

## Keep trajectory groups separate in v5 evaluation

- **Date recorded:** 2026-11-23; experiment date unknown. **Status:** Confirmed for the documented v5 comparison. **Source:** [v5 experiment README](../../../docs/model_comparisons/truth_v5_model_comparison.md), [model training code](../../../src/trajectory_cleanup/models.py). **Evidence and rationale:** Outer folds hold out whole trajectories; supervised thresholds use grouped inner training folds. The model family and features were informed by prior experiments, so the overall selection is not an untouched external test.

## Radius multiplier differs by version

- **Date recorded:** 2026-11-23. **Status:** Confirmed version-specific difference; do not silently reconcile. **Sources:** [historical Truth v1 specification](<../../../docs/labels/GROUND_TRUTH_v1.md>), [current adapter](../../../src/trajectory_cleanup/features.py), [feature dictionary](../../../docs/FEATURES.md). **Evidence:** The historical v1 reference describes a 2x 4G radius; the current comparison adapter and shared feature definitions use supplied radii without that multiplier. **Rationale:** Preserve historical reproducibility while documenting the later behavior. The current script does not retroactively redefine the historical labeled file.

## Configured output and non-overwrite behavior

- **Date recorded:** 2026-11-23; implementation recorded in commit `9bc178f`. **Status:** Confirmed in [output path code](../../../src/trajectory_cleanup/output_paths.py) and [pipeline guide](../../../docs/README_REFACTOR.md). **Decision and rationale:** New runs use configured project output paths; an existing output name results in a timestamped sibling rather than intentional replacement. For later prediction, identify the intended training bundle explicitly.

## Ranking metrics for future runs

- **Date:** 2026-11-23. **Status:** Confirmed project request; implementation in the shared pipelines. **Source:** [ranking metric implementation](../../../src/trajectory_cleanup/pipelines.py), [pipeline guide](../../../docs/README_REFACTOR.md). **Decision and rationale:** Report ROC AUC and average precision from continuous suspiciousness scores where available, alongside the existing threshold-based metrics; average precision helps interpret ranking under class imbalance. Mark them undefined when only hard decisions are available or the evaluation population has one reference class. State reference, scope, score direction and that full-fit results are in-sample. The requested metrics measure agreement with reference labels, not physical accuracy. **Author:** project request; implementation by an AI coding agent.
