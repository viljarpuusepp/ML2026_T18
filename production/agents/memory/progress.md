# Progress

**Last reviewed:** 2026-11-24. **Status:** repository snapshot, not a team-approved roadmap. **Source:** Git working tree and files cited below.

- The shared package exposes `train`, `predict` and `predict-v5` through [run.py](../../../run.py). [Config presets](../../../configs) include v3, v4 KNN and v5. Historical scripts and reports remain; the [pipeline guide](../../../docs/README_REFACTOR.md) says not all old workflows or reports have migrated.
- Repository data and historical artifacts are under [data](../../../data); default run paths in configs point to an external local project location. Whether those paths and artifacts are available to another teammate must be checked, not assumed.
- [V5 held-out comparison](../../../docs/summaries/truth_v5_COMPARISON_SUMMARY.md), [v3 comparison](../../../docs/summaries/truth_v3_COMAPRISON_SUMMARY.md), and [v4 unsupervised comparison](../../../docs/summaries/v4_SUMMARY.md) provide historical reference results, subject to their stated population and leakage limitations.
- On 2026-11-23, `python run.py --help` and `python -m unittest discover -s tests -q` were run from the repository root; six tests passed locally. This is not evidence of hosted CI, a full retraining run, or a deployment.
- ROC AUC and average precision were added for future score-bearing model reports; see [the pipeline guide](../../../docs/README_REFACTOR.md) and [experiment index](experiments.md). Eight tests passed in a staged local check; historical outputs were not recomputed.
- Shared memory and agent pointers were added for review; no commit, push, publication or external service is implied. Git history after this snapshot must be inspected to know whether the team has adopted them.

- On 2026-11-24, a supervised record-state HMM experiment was completed on v5 with grouped holdouts. Its posterior F1 was 44.54%, below the same emission model without transitions (68.94%); see [HMM results](../../../docs/HMM_RESULTS.md). This is a reference-agreement experiment, not a production decision.
- On 2026-12-06, Ibrahim's feature test (22 Nov) was merged into main and the circle-overlap rule was scored against v3 hand, v4 pattern and v5 labels; see the [feature test README](../../../models/feature_engineering_v3/README.md).

## Candidate next steps, not commitments

1. Team reviews the memory wording, label semantics and source links; resolve any privacy and ownership concerns.
2. Decide which independent reference and dataset should be used for the next comparison; retain provenance and prevent cross-trajectory leakage.
3. Confirm a shared input/artifact location and review default machine-specific paths before another teammate runs a pipeline.

- 2026-12-15: Legacy comparison folders removed after refactor. The shared predictor, application filter and comparison runner remain in src; the historical ROC figures, their generators, and experiment-specific documentation have been relocated. See [reproduction guide](../../../docs/reproduce.md).

- 2026-12-15: After the archive move, protected `artifacts/originals/` from comparison summary/export and runner writes; redirected default V1 and first-dataset filter reruns to non-overwriting paths; verified the historical V1 reference and documented the 15 label differences with multiplier 1. The new 15-minute rule study reproduces its published metrics and SQLite/Python decisions. See [the updated project assessments](../../../docs/README.md#project-completion-assessments) and [team contributions](../../../contributions/CONTRIBUTIONS.md).

- 2026-12-15: Completed new 23-trajectory Truth v3 comparison with 36 supervised features, 35-feature rare-cluster and clean eight-feature Isolation Forest controls on common held-out folds. HGB F1 40.41% (manual), AND precision 86.35%; all nine fitted predictions tested on one trajectory. See [selected-feature summary](../../../docs/summaries/truth_v3_OPTIMAL_FEATURES_SUMMARY.md) and [model guide](../../../docs/models/MODEL_GUIDE.md). Row-level outputs remain external.
