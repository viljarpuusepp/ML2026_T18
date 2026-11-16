# Unsupervised models on teammate v4 files

This experiment runs rare-cluster K-means and clean Isolation Forest on the 23 trajectories in `C:\Run\ut\Machine Learning\ReachU\Labeled v4`. The pattern and transition CSVs describe the same records. Their raw fields were checked before the two labels were joined by unique step. The model input contains only underlying measurements, not `label`, `pattern`, transition strings, or v3 labels.

All 535,572 teammate-file records were used. No application allowlist was applied. This differs from the earlier v3 model comparison: 86,527 additional records with applications outside the v3 allowlist are present, and `Data_track1` is absent. No new labels were generated for that missing dataset. `dataset/input_audit.csv` records counts and SHA-256 hashes of both teammate inputs and the matching v3 files.

## Models and validation

- **Rare cluster:** 8 K-means clusters on episodes, with fixed random seed 42; training episode clusters comprising at most 5% of training episodes are flagged. Uses the 19 original episode features plus eight cell-context features and their eight unknown indicators. Imputation and robust scaling are fitted only on training episodes.
- **Clean Isolation Forest:** 200 trees on eight clean episode features, with a training-set 95th-percentile anomaly-score cutoff. Median imputation is fitted only on training episodes.

Both are unsupervised, and use offline context from preceding and following episodes. Radius values are taken as supplied, without a 4G multiplier. See `FEATURES.md` for definitions. Episode rather than row weighting means a nominal 5% episode threshold does not imply 5% of records will be flagged. The out-of-fold results use five GroupKFold splits, holding out whole trajectories, including preprocessing and fitting. Full-fit model outputs on these same records are in-sample. Model choice/settings were based on prior experiments, so this is not an untouched external test of the entire model-selection process.

## What the labels mean

Teammate files contain `label` values 0 and 1. Pattern-file `label=1` always has an `ABA`, `ABBA` or `ABnA` pattern value; the precise meaning of the transition label is not established. `results/agreement_metrics.csv` treats 1 as positive for conditional comparison, not as proof that either label denotes a wrong observation. Confirm semantics with the teammate before interpreting these metrics as anomaly-detection performance. V3 labels are used only for evaluation on matched steps; `v3_direct_manual` separates direct manual labels from inferred or rule-generated labels. Manual decisions are not independently verified physical locations.

## Outputs

- `SUMMARY.md`: held-out flag rates, agreement and coverage.
- `results/agreement_metrics.csv` and `metrics_by_trajectory.csv`: confusion counts and rates for each teammate label set and for matched v3 subsets. Rows for full fit are explicitly in-sample. `results/coverage_10_seconds.csv` reports coverage of observed intervals; inaccurate times and unverified positions prevent a one-correct-point guarantee.
- `results/out_of_fold/<trajectory>/`: labeled, retained and suspicious files for each model. `suspicious` and `model_suspicious` are model decisions. `pattern_label`, `pattern`, `transition_label`, transition columns, and available v3 reference fields remain separate.
- `results/full_fit/<trajectory>/`: corresponding files from models fitted on all 23 trajectories; these are in-sample for these files.
- `dataset/sources/`: matched record-level inputs and references. `prepared/manifest.json` records feature order and boundaries.
- `model_run/models/`: reusable full-fit models. `predict_unsupervised.py INPUT.csv --output NEW_FOLDER` applies them to one trajectory and writes each model's labeled, retained and suspicious files. It does not apply an application filter; filter input explicitly if desired. Repeated application to these training trajectories is in-sample.

## Reproduce

Requires Python, numpy, pandas, scipy, scikit-learn, joblib and threadpoolctl. Start from a clean copy without generated `dataset`, `prepared`, `model_run` or `results` directories. From that directory run:

```powershell
python prepare_data.py
python train_unsupervised.py
python export_evaluate.py
python make_summary.py
python verify_results.py
```

`episode_features.py`, `build_cell_features.py`, `prepare_features.py`, and `train_models.py` provide shared helper functions. `train_unsupervised.py` is the training entry point for this experiment. `verify_results.py` checks trajectory-disjoint folds, source hashes, labels and identities, confusion counts, and observed 10-second coverage. Output export verifies all record partitions against model decisions. Original teammate and v3 files are not modified.
