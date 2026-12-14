**DISCLAIMER: this document was modified using AI**

# Unsupervised models on teammate v4 files

This experiment runs rare-cluster K-means and clean Isolation Forest on the 23 trajectories in the [archived V4 label sets](../labels/labeling_logic.md#labeled-v4-pattern-and-transition-reference-labels). The pattern and transition CSVs describe the same records. Their raw fields were checked before the two labels were joined by unique step. The model input contains only underlying measurements, not `label`, `pattern`, transition strings, or v3 labels.

All 535,572 teammate-file records were used. No application allowlist was applied. This differs from the earlier v3 model comparison: 86,527 additional records with applications outside the v3 allowlist are present, and `Data_track1` is absent. No new labels were generated for that missing dataset. `dataset/input_audit.csv` records counts and SHA-256 hashes of both teammate inputs and the matching v3 files.

## Models and validation

- **Rare cluster:** 8 K-means clusters on episodes, with fixed random seed 42; training episode clusters comprising at most 5% of training episodes are flagged. Uses the 19 original episode features plus eight cell-context features and their eight unknown indicators. Imputation and robust scaling are fitted only on training episodes.
- **Clean Isolation Forest:** 200 trees on eight clean episode features, with a training-set 95th-percentile anomaly-score cutoff. Median imputation is fitted only on training episodes.

Both are unsupervised, and use offline context from preceding and following episodes. Radius values are taken as supplied, without a 4G multiplier. See [feature definitions](teammate_v4_unsupervised/FEATURES.md) for definitions. Episode rather than row weighting means a nominal 5% episode threshold does not imply 5% of records will be flagged. The out-of-fold results use five GroupKFold splits, holding out whole trajectories, including preprocessing and fitting. Full-fit model outputs on these same records are in-sample. Model choice/settings were based on prior experiments, so this is not an untouched external test of the entire model-selection process.

## What the labels mean

Teammate files contain `label` values 0 and 1. Pattern-file `label=1` always has an `ABA`, `ABBA` or `ABnA` pattern value; the transition rule gives `label=1` to transition combinations observed fewer than 20 times within a trajectory. `results/agreement_metrics.csv` treats 1 as positive for conditional comparison, not as proof that either label denotes a wrong observation. Both label sets are rule-based references for this comparison. V3 labels are used only for evaluation on matched steps; `v3_direct_manual` separates direct manual labels from inferred or rule-generated labels. Manual decisions are not independently verified physical locations.

## Outputs

- `SUMMARY.md`: held-out flag rates, agreement and coverage.
- `results/agreement_metrics.csv` and `metrics_by_trajectory.csv`: confusion counts and rates for each teammate label set and for matched v3 subsets. Rows for full fit are explicitly in-sample. `results/coverage_10_seconds.csv` reports coverage of observed intervals; inaccurate times and unverified positions prevent a one-correct-point guarantee.
- `results/out_of_fold/<trajectory>/`: labeled, retained and suspicious files for each model. `suspicious` and `model_suspicious` are model decisions. `pattern_label`, `pattern`, `transition_label`, transition columns, and available v3 reference fields remain separate.
- `results/full_fit/<trajectory>/`: corresponding files from models fitted on all 23 trajectories; these are in-sample for these files.
- `dataset/sources/`: matched record-level inputs and references. `prepared/manifest.json` records feature order and boundaries.
- `model_run/models/`: reusable full-fit models. [the consolidated predictor](../reproduce.md#apply-saved-comparison-models) applies them to one trajectory and writes each model's labeled, retained and suspicious files. It does not apply an application filter; filter input explicitly if desired. Repeated application to these training trajectories is in-sample.

## Reproduction

See the [saved summary](../summaries/v4_SUMMARY.md) for the historical results.

Run from the repository root after installing the project and restoring the reference artifacts. See [replay commands](../../production/rerun_scripts/README.md) for setup and original-script replays.

```bash
python -m model_comparisons.run_comparison --version v4
```

The default replay reuses the archived V4 inputs. It evaluates model results against saved V4 labels. See the [V4 label section](../labels/labeling_logic.md#labeled-v4-pattern-and-transition-reference-labels) and the [optional regeneration steps](../replay-validation.md#teammate-v4-unsupervised-comparison) for the separate labeling workflow.

Historical experiment documentation: [exact feature specification](teammate_v4_unsupervised/FEATURES.md).
