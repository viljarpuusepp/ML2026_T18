# Experiment artifacts

This directory separates **historical experiment inputs and results** from **regenerated runs**. It is not the source-code directory; use the Python modules under [src](../src) and configurations under [configs](../configs).

## Directory layout

| Directory | Contents |
|---|---|
| [originals/](originals/) | Versioned reference artifacts from the earlier experiments: assembled datasets, prepared features, fitted model bundles, saved predictions, evaluation metrics and compressed result archives, where available. |
| [reruns/](reruns/) | Destination for fresh experiments and replay runs. Large generated files are deliberately kept out of Git. |

The historical comparisons are organized by experiment:

- [Standalone supervised V2 experiments](<originals/Supervised models/>): first-dataset supervised models, cross-validation and robustness.
- [First-dataset unsupervised experiments](<originals/Unsupervised models/>): rare-cluster and Isolation Forest results.
- [V2–V3 comparison including the first trajectory](originals/truth_v2_model_comparison_v3_with_first/) and [Truth V3 comparison](originals/truth_v3_model_comparison/).
- [Teammate V4 unsupervised comparison](originals/teammate_v4_unsupervised/).
- [Truth V5 comparison](originals/truth_v5_model_comparison/), including the tree ensemble run.

The raw reference-label files are under [data/labels](../data/labels); the original V1 label build and its explicitly reproduced output are under [outputs/v1_original](../outputs/v1_original) and [outputs/v1_replay](../outputs/v1_replay). The [feature dictionary](../docs/FEATURES.md), [model guide](../docs/models/MODEL_GUIDE.md), and [historical summaries](../docs/summaries) describe the features, algorithms, populations and metrics.

## Using the artifacts

- Treat `originals/` as read-only. Do not train, export or regenerate results over a historical run.
- Some large inputs or models are packaged in `.7z` files; unpack them into a separate run directory when needed. The comparison runner restores packaged datasets; the historical V5 base model bundle is in `model_run.7z`.
- Use out-of-fold predictions for held-out evaluation and full-fit models for application to new input. Full-fit predictions on their training trajectories are in-sample.
- Each CSV's suspicious field represents the particular experiment's reference or model decision. Check the run's methodology, label origin and population before comparing metrics across versions.
- Avoid committing new large model bundles or generated trajectory CSVs without a team decision. Keep local or shared external runs separate.

Start with the [reproduction guide](../docs/reproduce.md) and [replay validation](../docs/replay-validation.md). The latter explains the differences between historical artifacts, reruns of original scripts, and reruns of the refactored implementation.
