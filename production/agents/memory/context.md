# Project context

**Recorded:** 2026-11-23. **Status:** Confirmed as a repository description, not an independently verified data assessment. **Author:** repository evidence; initial synthesis by an AI coding agent.

The repository describes its task as improving trajectory data in mobile networks. It contains exploratory analysis, reference labels, anomaly-filter experiments and a reusable Python package. The objective is to compare ways of identifying suspicious location records and retaining useful observations; the repository does not establish a verified real-world position for every record. Sources: [project overview](../../../docs/README.md), [pipeline guide](../../../docs/README_REFACTOR.md), [v5 comparison](../../../docs/model_comparisons/truth_v5_model_comparison.md).

## Repository map

- [run.py](../../../run.py): command entry point; [src/trajectory_cleanup](../../../src/trajectory_cleanup) holds shared feature, training, prediction and utility code.
- [configs](../../../configs): experiment and path presets. `project_root` defaults to a machine-specific path outside the repository; each teammate must review paths locally. Output data should remain in the configured project output location, not automatically in Git.
- [data](../../../data): repository-owned datasets and historical artifacts, including compressed archives. [docs](../../../docs) and experiment directories retain source reports. Do not duplicate datasets into memory.
- [EDA notebook](../../../notebooks/preprocessing.ipynb) and [rare-cluster notebook](<../../../notebooks/Data_track1_rare_cluster.ipynb>): exploratory and historical analyses, not independently verified operational truth.

## Data and reference-label boundaries

Records carry a `step` identifier within a trajectory, timestamps, tower/cell-related coordinates and event attributes. Matching across versions requires the correct trajectory plus `step` and checks on coordinates, timestamps and relevant identifiers; `step` alone is not globally unique. The v5 assembly documents its matching and missing-label treatment in the [v5 label README](<../../../docs/labels/Labeled_v5.md>).

V5 combines v3 suspicious decisions with v4 **pattern** `label=1` by logical OR. V4-only records have no v3 decision; absence is not a false decision. V4 transition labels are not the v5 reference. The first dataset has no v4 counterpart in the v5 label assembly, but the 23-trajectory v5 **model comparison** excludes it. These are different populations. Source: [v5 labels](<../../../docs/labels/Labeled_v5.md>) and [comparison report](../../../docs/summaries/truth_v5_COMPARISON_SUMMARY.md).

## Modeling constraints

The feature builder groups consecutive records into location episodes and may use preceding **and following** episodes. These workflows are offline; changing to online scoring requires a separate design and evaluation. Cell radii bound approximate circular uncertainty; sector angles are not modeled by these circular features. Timestamps and file sequence can be unreliable, and ten-second coverage based on them does not prove a correct measurement. Sources: [feature definitions](../../../docs/FEATURES.md), [v5 comparison](../../../docs/summaries/truth_v5_COMPARISON_SUMMARY.md).
