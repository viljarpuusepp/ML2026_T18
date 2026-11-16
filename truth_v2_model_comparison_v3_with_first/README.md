# Model comparison: filtered v3 plus first dataset

This comparison includes 24 trajectories. The 23 v3 inputs are `C:\Run\ut\Machine Learning\ReachU\v3_data_filtered` and their labels are in `Labeled`. The first trajectory comes from `Data_track1.csv` and `Labeled\First dataset\ground_truth_v2_labeled.csv`.

The exact case-sensitive ReachU application allowlist (EMM, ESM, S1-AP, S1-AP-VOICE, 5GMM, 5GSM, Nsmf, NG-AP) was applied to the first dataset as requested. It retains 6,695 of 15,875 nonempty records; 9,180 `NSMF` records, including 51 labeled suspicious, are excluded. Another 5,133 completely empty trailing rows were ignored. The resulting population has 455,740 records: 369,251 direct manual transfers, 2,385 inferred duplicate resolutions and 84,104 Truth v1 rule labels.

All 23 v3 labels were matched to filtered data by trajectory and step with source-field checks; the first dataset was matched by step, timestamp, coordinates and other raw fields. Hashes and per-source counts are in `dataset/input_audit.csv`, filter counts in `dataset/dataset_summary.json` and `dataset/v3_filter_audit.csv`. The first trajectory's `indoor` and `celltype_name` are absent and remain missing. The raw and label inputs are not modified.

## Methods and evaluation

The same five approaches as the earlier v3 comparison are used: rare K-means clusters (training episode share at most 5%); clean Isolation Forest (95th-percentile training cutoff); 15-neighbor distance-weighted KNN (threshold chosen on training-only grouped inner folds); Truth v1 rules (no network radius multiplier); and the ReachU attribute filter (retain when cell_updated_flag is missing and apn_name is not ims; a missing APN is retained if the flag is missing). The ReachU attribute filter is separate from the application allowlist applied to all inputs.

Five outer GroupKFold splits hold out complete trajectories, including the first as its own group. Imputation, scaling, model fitting and KNN threshold selection are restricted to training groups. Out-of-fold (OOF) results are held out by trajectory. Full-fit model files are fitted on all 24 and predictions on them are in-sample.

Reference labels include rule-generated and inferred decisions. `results/metrics_by_label_origin.csv` and `metrics_by_trajectory_and_origin.csv` distinguish direct manual transfers, inferred duplicate resolutions and Truth v1-generated labels. Evaluating Truth v1 on labels created by itself is circular; direct-manual held-out results are more informative but still assess agreement with reference labels, not verified physical accuracy. Time and location data can be uncertain, and nearly all directly labeled suspicious observations remain concentrated in one trajectory.

The original 19 episode features and clean Isolation Forest features are unchanged. `indoor` and `celltype_name` are preserved but not used by these five reproduced methods. Full trajectory context includes later observations, so these are offline methods. See `FEATURES.md`.

`results/coverage_10_seconds.csv` shows observed original-timestamp intervals with and without a retained record. It excludes intervals with no input records; retained points are not proven correct and timestamps may be wrong. This does not guarantee one correct record per interval.

## Files

- `dataset/training_dataset.csv` and `dataset/sources/`: complete record-level data and label provenance.
- `results/out_of_fold/<trajectory>/` and `results/full_fit/<trajectory>/`: one labeled and one retained CSV per method, including `Data_track1`. `suspicious` and `model_suspicious` contain the method decision; `truth_v2_suspicious` and label-origin fields contain the reference. A retained CSV excludes model-suspicious rows.
- `results/comparison/<trajectory>_comparison.csv`: both scopes for Trace's comparison view. Load the corresponding filtered trajectory, then this comparison file. For the first trajectory, `dataset/sources/Data_track1.csv` is the filtered source.
- `results/metrics_by_label_origin.csv`, `results/metrics_by_trajectory_and_origin.csv`, `results/agreement_metrics.csv`: confusion counts and metrics. `results/runtime_by_trajectory.csv` and `runtime_environment.json`, when present, document the measured prediction timing methodology.
- `model_run/models/`: full-data model artifacts and preprocessors. `predict_new.py` applies the fitted models to one compatible already-filtered trajectory; saved predictions on these same inputs are in-sample. `SUMMARY.md` contains held-out findings.

## Reproduce

Use Python with numpy, pandas, scipy, scikit-learn, joblib and threadpoolctl. Work in a fresh copy, with paths adjusted if inputs have moved. The scripts avoid overwriting output directories:

```powershell
python build_v3_dataset.py --output dataset
python add_first_dataset.py --dataset dataset
python prepare_features.py
python train_models.py
python export_results.py
python provenance_metrics.py
python verify_experiment.py
python benchmark_methods.py
python make_summary.py
```

`add_first_dataset.py` rewrites only the freshly generated training CSV in `dataset`, preserving original input files. Timing is one approximate wall-clock run on this machine, with model-loading time separately recorded; it is not a guarantee for a different machine or deployment.
