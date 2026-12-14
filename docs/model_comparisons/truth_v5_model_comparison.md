**DISCLAIMER: this document was modified using AI**

# Truth v5 model comparison

The experiment uses 535,572 records across the 23 newer trajectories from `Labeled v5`. The first dataset is deliberately excluded, consistent with the recent model comparison. All v4 applications are included; the earlier ReachU application allowlist is not applied. V5 marks a record suspicious if the v3 decision or Marielin's v4 **pattern** label marks it for removal. V4-only records have no v3 decision; missing v3 labels remain missing, not false. The v4 transition labels are not used as truth.

V5 is an operational reference, not independently verified physical ground truth: it combines v3 manual, inferred duplicate and rule-derived decisions with pattern-derived v4 labels. Agreement with v5 partly measures imitation of the pattern-labeling process. Input hashes and per-trajectory counts are in `dataset/input_audit.csv`. The 35 input features and 8 clean Isolation Forest features were reused from `teammate_v4_unsupervised` only after verifying every trajectory's underlying raw fields and rebuilding both feature matrices from the v5 files. No label, pattern or reference column is a model input. V5 combines timestamp formats, so the legacy Truth v1 rule is run with explicit mixed-format UTC parsing for row and episode timestamps; its radius multiplier is one.

## Methods

- **Rare cluster:** 8 K-means clusters on episodes, seed 42; flag a cluster if it contains at most 5% of training episodes. Robust scaling and median imputation are fitted on training episodes only.
- **Clean Isolation Forest:** 200 trees, seed 42; flag scores at or above the 95th percentile of the training-episode scores. Median imputation is fitted on training episodes only.
- **KNN:** 15 distance-weighted neighbors, median imputation and robust scaling. A score threshold is chosen by F1 on two grouped inner folds of each training portion.
- **Random forest:** 60 trees, max depth 18, min leaf 10, `balanced_subsample`, seed 42. Median imputation with indicators is trained on training data.
- **Histogram gradient boosting:** 100 iterations, learning rate 0.07, max 31 leaves, min leaf 20, L2 regularization 1, balanced class weight, seed 42. Median imputation with indicators is trained on training data.
- **Either model** flags when either tree ensemble flags; **both models** flags only when both do. These are fixed combinations of the separately chosen thresholds.
- **Truth v1** and **ReachU filter** are applied rules, not trained. ReachU retains rows when `cell_updated_flag` is missing and `apn_name` is not `ims`; missing APNs are retained when the flag is missing. This rule is separate from the application allowlist, which was not applied.

KNN, rare cluster and the tree ensembles use 19 episode features and eight cell-context features plus eight unknown indicators, 35 in total. Isolation Forest uses eight clean features. [feature definitions](truth_v5_model_comparison/FEATURES.md) describes the definitions; the tree models use the same 35 inputs with training-fold median imputation. All features are offline: they can use observations after a record within the same trajectory. Each episode has one shared model decision, even if individual labels within an episode differ. Radius values are used as supplied without an additional 4G multiplier.

## Validation and references

Five outer GroupKFold splits hold out complete trajectories. Imputation, scaling and fitting use training groups only. KNN and the tree ensembles select thresholds on two grouped inner folds, maximizing F1 against v5 labels using only outer-training trajectories. Model and feature choices were informed by prior experiments on these trajectories; cross-validation does not make the entire selection process an untouched external test. Weighted tree scores and KNN scores are not calibrated probabilities. Full-fit models refitted on all 23 trajectories are saved for use on new trajectories; their predictions on these same training trajectories are in-sample.

`results/agreement_metrics.csv` and `metrics_by_trajectory.csv` contain three distinct references:

- `truth_v5_all`: agreement with the v5 union on all 535,572 records, the primary comparison.
- `v4_pattern_all`: agreement with Marielin's v4 pattern decision on the same records.
- `v3_direct_manual`: agreement against the original v3 manual decision for the 362,608 matched direct-manual records. This is the **v3 reference**, not v5's union label for those rows; a v4 removal may disagree with it.

These are not claims of physical accuracy. V4 pattern-derived labels are correlated with trajectory patterns that can also inform the model features. The first dataset is absent from each comparison.

## Files

- `SUMMARY.md`: out-of-fold confusion matrices, precision, recall, F1 and retention, and coverage. `results/recall_by_label_source.csv` separates positive records by v3/v4 provenance and v4 pattern type.
- `results/out_of_fold/<trajectory>/`: each method's labeled, retained and suspicious CSV, plus `false_positive_v5` and `false_negative_v5` diagnostic records. A v5 disagreement is not proof of an incorrect location. These are record files; to inspect original jumps in Trace, load the original records and select an original-jump view.
- `results/full_fit/<trajectory>/`: labeled, retained and suspicious CSVs from full-fit models, in-sample on these trajectories.
- `results/comparison/<trajectory>_comparison.csv`: Trace's existing five-method comparison schema for rare cluster, Isolation Forest, KNN, Truth v1 and ReachU. Tree-ensemble outputs can be loaded as individual CSV files.
- `results/coverage_10_seconds.csv`: observed UTC timestamp intervals with retained records and nonpositive-gap indicators. Empty input intervals are excluded; timestamps may be wrong, and coverage does not prove a correct observation.
- `model_run/models` and `ensemble_run/models`: fitted models, preprocessors and full-fit thresholds. [the consolidated predictor](../reproduce.md#apply-saved-comparison-models) applies the saved full-fit models and rules to a single trajectory and creates labeled, retained and suspicious files. The script does not apply an application filter. Predictions on the training trajectories are in-sample.
- `prepared/` contains feature arrays and the group manifest. `dataset/sources/` contains the matched v5 source records; `truth_v5_suspicious` is the reference and `v3_direct_manual` identifies the separate manual subset. `suspicious` in a model output is the model's decision.

## Reproduction

See the [saved summary](../summaries/truth_v5_COMPARISON_SUMMARY.md) for the historical results.

Run from the repository root after installing the project and restoring the reference artifacts. See [replay commands](../../production/rerun_scripts/README.md) for setup and original-script replays.

```bash
python -m model_comparisons.run_comparison --version v5
```

The default replay reuses archived V5 data and prepared features and stages the V4 provenance inputs. A rebuild requires the V5 labels plus the corresponding V4 source records and prepared arrays. The [replay guide](../reproduce.md) explains the distinction between an archived input and a rebuilt one.

Historical experiment documentation: [exact feature specification](truth_v5_model_comparison/FEATURES.md) and [recorded Python/library versions](truth_v5_model_comparison/environment.txt).
