# Viljar Puusepp — project contribution

**Scope:** project work and repository history through 15 December 2026. This account was drafted with ChatGPT using the project work history and checked against repository evidence. The experiments measure agreement with reference labels, not verified physical locations.

## Data preparation and labeling

- Investigated the original 15,875-record trajectory, the cell-coordinate and radius fields, timestamp quality, suspicious excursions, and valid long movements.
- Developed and iteratively reviewed the spatial and temporal rules behind Truth v1; established the agreed reference and documented its columns, label reasons, and limitations. Later removed the additional 4G radius multiplier for current runs while preserving the historical reference.
- Manually reviewed jumps on the map and produced Truth v2 and expanded Truth v3 manual labels. Distinguished direct manual labels, inferred duplicate decisions, and rule-generated or assumed labels.
- Matched the newer v3 data against existing labels, investigated duplicate and conflicting observations, introduced application-filtered training populations, and documented the differences between label versions.
- Combined the v3 decisions with Marielin's v4 pattern labels to build Truth v5, preserving source-label availability and provenance rather than treating missing labels as known negatives.

Evidence: [Truth v1 reference](../docs/labels/GROUND_TRUTH_v1.md), [v3 methodology](../docs/model_comparisons/truth_v3_model_comparison.md), [v5 label union](../docs/labels/Labeled_v5.md), and commits `f9fc6cd`, `0328fe3`, `b095b4c`, and `ed66900`.

## Modeling and evaluation

- Developed and compared the episode-based rare-cluster and clean Isolation Forest approaches for unlabeled data; experimented with clustering rarity thresholds and alternative feature sets.
- Developed the supervised KNN, Random Forest, and Histogram Gradient Boosting comparisons and tree-model combinations with the shared trajectory features. Investigated grouped cross-validation, forward validation, training-only thresholds, and the effect of different label versions.
- Ran robustness experiments and the supervised Hidden Markov Model experiment; compared state-transition predictions with the emission-only classifier.
- Prepared model outputs (labeled, retained and suspicious records), confusion matrices, precision, recall, F1, ROC/AUC, time-window coverage, and runtime benchmarks. Compared models against the ReachU baseline and assessed the stricter speed/radius rule.
- Examined why labels and performance differ across references, and intentionally kept manual-label and combined-label assessments separate.

Evidence: [rare-cluster results](../docs/reports/RARE_CLUSTER_RESULTS_REPORT.md), [v2 supervised studies](<../docs/Supervised models/supervised_episode_models_v2.md>), [v3 summary](../docs/summaries/truth_v3_COMAPRISON_SUMMARY.md), [v5 summary](../docs/summaries/truth_v5_COMPARISON_SUMMARY.md), [HMM results](../docs/HMM_RESULTS.md), and [project assessments](../docs/README.md#project-completion-assessments).

## Tools and software engineering

- Designed and iteratively developed the separate Trace trajectory inspection tool (outside this repository): original versus retained jumps, annotation and export, cell-radius overlap, day/time filtering, model comparisons, route display and playback. Used the tool to inspect trajectories and improve manual labels. Its output files, rather than the external UI source, are part of the repository evidence.
- Introduced the code used for saved-model application, and non-overwriting output directories. Refactored my code into the initial reusable Python package and configurable train/predict workflows based on instructions that were given to me. Marielin subsequently refactored and validated the repository, including the historical comparison workflows; I reviewed and integrated the merge, repaired regressions, and preserved historical plots and documentation.
- Contributed repository documentation, feature explanations, comparison reports, and reproducibility checks. Prepared two project-completion assessments against different label policies, including coverage and computation cost.

Evidence: [configurable pipeline guide](../docs/README_REFACTOR.md), [reproduction guide](../docs/reproduce.md), [refactor overview](../docs/refactor-overview.md), [v5 assessment](../docs/PROJECT_COMPLETION_ASSESSMENT.md), and [v3 assessment](../docs/PROJECT_COMPLETION_ASSESSMENT_TRUTH_V3.md). At reviewed commit `159856d`, Git recorded 49 commits under my two author identities; this is an authorship count, not a measure of contribution size or quality.

Ibrahim's attribute-filter, SQL, feature-importance and 15-minute-filter studies, and Marielin's v4 labeling, subsequent refactor and rerun validation, are credited separately in [the team contribution overview](CONTRIBUTIONS.md).
