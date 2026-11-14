# Trajectory filter comparison

This experiment compares five methods against the supplied v2 decisions, not independently verified physical accuracy. The 24 input trajectories contain 867,774 usable records. 712,459 have supplied labels, while 155,315 records on unlabelled days are assumed not suspicious. The unmatched 2,550 label rows lie outside the supplied filtered input. The 5,133 completely empty trailing rows from Data_track1 were omitted. See `dataset/input_audit.csv`, `dataset/unmatched_label_rows.csv`, and `dataset/dataset_summary.json`.

Records are joined by trajectory and step, with UTC timestamp and coordinate checks; a conflicting or duplicate identifier stops the build. Original fields and label origin are in `dataset/training_dataset.csv`. Each source file and the joined output are already filtered inputs. Missing labels are assumptions, not a new manual review.

## Methods

- **Rare cluster:** fit K-means with eight clusters to the existing episode features, median imputation and robust scaling, using training episodes only. Clusters containing at most 5% of training episodes are classified suspicious.
- **Clean Isolation Forest:** existing clean episode features, median imputation, 200 trees, and a cutoff at the training set's 95th percentile of anomaly scores. It is unsupervised and has no network-specific radius multiplier.
- **KNN:** 15 neighbors with distance weighting, median imputation, missing indicators and robust scaling. Features use the existing episode feature definitions, including observations before and after a record. It is therefore an offline method. Two grouped inner folds choose the threshold by F1 from 0.05, 0.10, 0.20, ..., 0.90; ties choose the larger threshold. The final model uses the best threshold on the outer out-of-fold scores.
- **Truth v1 rules:** the existing rule script applied separately to each trajectory. The historical 4G multiplier is replaced by 1 for every network, so this is a modified v1 baseline rather than an exact reproduction of historical results.
- **ReachU attribute filter:** retains a row when `cell_updated_flag` is missing and `apn_name` is not `ims`. A missing APN is retained when the flag is missing. These are fixed rules, not fitted models.

The three fitted models use only training trajectories in each outer fold. Feature preprocessing and KNN threshold selection are performed inside the relevant training portion. GroupKFold assigns entire trajectories to each of five test folds; episode features are built separately per trajectory. Models were then fitted on all input trajectories for the full-fit files. Full-fit results are in-sample and should not be interpreted as independent test performance. The fixed baselines are the same in both scopes. `model_run/model_metadata.json` contains the threshold and group assignments.

## Files and Trace

- `dataset/training_dataset.csv`: record-level data and `truth_v2_suspicious`, `label_origin`, `trajectory_id` and `input_row`.
- `prepared/manifest.json`: trajectory and feature definitions; `prepared/features.npz`: episode features and row mappings.
- `model_run/models/`: reusable fitted models and preprocessing. Exact episode feature creation is in `episode_features.py` and `prepare_features.py`.
- `results/agreement_metrics.csv`: confusion counts and precision, recall, F1 and retention as fractions. `manual_labels_only` excludes assumed negatives; `all_labels` includes them. Fold rows describe the five outer test portions. An empty metric means its denominator is zero.
- `results/coverage_10_seconds.csv`: original-timestamp bins that contain at least one retained record, by trajectory, scope and model. A bin without a retained row does not establish that a valid physical observation existed; timestamps may be wrong or delayed.
- `results/out_of_fold/<trajectory>/` and `results/full_fit/<trajectory>/`: labeled and retained CSVs for every method. `model_suspicious` is the prediction, while `truth_v2_suspicious` is the supplied or assumed reference. The long `label_source` path remains in the dataset instead of being repeated in each output.
- `results/comparison/<trajectory>_comparison.csv`: load the matching original trajectory in Trace, then load this file under **Compare models**. Select out-of-fold or full-fit and toggle methods. Colors and offsets are visual only; a displayed line connects consecutive original records and appears for a model only when both are retained. Clicking shows original endpoint data. Toggling preserves the current map view.

`results` includes records from all days. Trace's selected day and other display filters continue to restrict what is visible. Neither labels nor raw coordinates are modified by comparison mode.

## Reproduction

Use Python with numpy, pandas, scipy, scikit-learn, joblib and threadpoolctl installed. Run from a new working folder containing these scripts. Existing output directories are deliberately not overwritten. The build script uses the input paths shown in its `ROOT`, `INPUT_DIR`, and `LABEL_DIR` constants; update those if files move.

```powershell
python build_training_dataset.py --output-dir dataset
python prepare_features.py
python train_models.py
python export_results.py
```

Large runs require substantial memory, disk space and time. Cross-validation results describe agreement with these labels and assumptions and may not generalize to new trajectories, devices or dates. Radius fields are used as supplied, without a 4G multiplier. No method validates the actual road route or timestamp.

To apply the saved full-fit models to one new already-filtered trajectory without retraining:

```powershell
python predict_new.py "C:\path\to\trajectory.csv" --output "C:\path\to\new_results"
```

This creates one labeled and one retained CSV per method. The destination must not already exist. For the legacy semicolon/decimal-comma format, name the input `Data_track1.csv`; other inputs are read as comma-delimited CSV. The output contains full-fit predictions, not out-of-fold test results. Do not split a trajectory into arbitrary pieces before scoring: episode context uses surrounding records within the supplied file.

Run `python test_comparison.py` for the focused automated checks. The export script checks each saved labeled and retained file against its corresponding row-level decisions. Browser checks exercised comparison toggles, endpoint gating, original jump details and stable map view in the offline map.

After exporting, run `python make_summary.py` to regenerate SUMMARY.md. Exact dependency versions are listed in environment.txt.
