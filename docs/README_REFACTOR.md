# Configurable trajectory cleanup

`run.py` is the root entry point. The `src/trajectory_cleanup` package contains one implementation of episode and cell features, grouped model training, prediction, I/O and configuration. Historical experiment scripts remain available, and their shared feature imports now use the package. Their version-specific logic remains separate.

## Setup

```powershell
python -m pip install -e .
python run.py --help
```

Edit `configs/truth_v5.json` to configure input files, output locations, folds, seed, thresholds and model parameters. Paths under `paths` are relative to `project_root` unless absolute. The default writes to `C:/Run/ut/Machine Learning/ReachU/pipeline_outputs/truth_v5`, outside this repository. The default input pattern selects newer v5 trajectories; the first dataset is not included and application filtering is disabled.

```powershell
python run.py train
python run.py predict --set 'paths.prediction_input="Labeled v5/e_6601_QC_752/e_6601_QC_752_labeled.csv"' --set 'paths.prediction_output="pipeline_outputs/prediction_6601"'
```

On some PowerShell versions quoting JSON strings through a native command can be awkward; editing the JSON file is always supported. `--set` values are JSON, e.g. `--set training.outer_folds=3` or `--set data.apply_application_filter=true`. If the output directory exists, a timestamped sibling is created and its path is printed. For subsequent prediction, set `paths.output_dir` to the training run you want to use.

## AUC and ranking metrics

New training runs add `roc_auc` and `average_precision` to `results/agreement_metrics.csv` alongside precision, recall and F1. Both use continuous scores where larger means more suspicious, with suspicious as the positive class. `average_precision` is scikit-learn average precision (a precision-recall summary), not trapezoidal PR AUC. Ranking metrics are calculated for KNN, random forest, histogram gradient boosting and Isolation Forest; the latter uses negative `score_samples` as its anomaly score. The score is included as `model_score` in those methods' labeled, retained and suspicious exports. Rare-cluster labels, either/both tree flags and the rule baselines have no defined continuous ranking score here, so their ranking metrics are blank. Both ranking metrics are blank for an evaluation population containing only one reference class.

`out_of_fold` AUC/AP pool scores from models trained on different held-out trajectory folds; interpret cautiously because score scales can vary across folds. `full_fit` metrics are in-sample for the training records. Scores are rankings, not necessarily calibrated probabilities. Average precision depends on the prevalence of positive reference labels. These metrics measure agreement with the chosen labels, not verified location accuracy. Existing historical reports are unchanged.

## Outputs and validation

Training performs grouped outer CV by trajectory, with training-only grouped inner CV for supervised thresholds, then refits on all input trajectories. `results/out_of_fold` contains held-out decisions; `results/full_fit` contains in-sample decisions. Each method creates labeled, retained and suspicious CSVs. `results/comparison` supports the existing five-model Trace comparison schema. `agreement_metrics.csv` compares to the configured input label, and `folds.json` and `config_used.json` record evaluation and settings. `models/bundle.joblib` is the fitted model bundle used by `predict`.

This initial shared runner does not reproduce every historical report, alternate reference breakdown, coverage diagnostic, or old version's input assembly. Historic folders contain those artifacts and procedures. Prior results are not silently relabeled or overwritten; the new package should be evaluated against the original results before claiming numerical equivalence. Labels, including v5 pattern-derived labels, are reference decisions rather than verified locations. Context uses future observations, so these are offline models.

The Truth v1 adapter retains the legacy rule source in the package and uses the supplied cell radii without a 4G multiplier. Its internal rule constants reflect the historical algorithm and are not yet configurable. Only load trusted joblib files.

Historical scripts import the shared episode feature implementation. Earlier experiments keep their original timestamp parser; v5 uses mixed-format parsing. Historical repository artifacts are now under `data/`. The new configurable runner currently covers the v5-style train and predict workflows; older standalone pipelines and reporting variants still require migration before every historical workflow is configuration-driven.

For a v3-label run using the previously assembled v3 source files, use `python run.py train --config configs/truth_v3.json`. This is a new run with the shared model settings, not a guarantee of reproducing the old v3 experiment. The preset includes the first dataset if present in those source files.

## Applying the saved Truth v5 comparison models

Use `python run.py predict-v5 --input "C:/path/to/input.csv" --output "C:/path/to/new-output"` to run the original comparison predictor and its saved models. `paths.v5_model_dir` identifies its folder. `--input` and `--output` also work with `run.py predict`, which instead loads the bundle created by this repository's `train` command. Relative input and output paths are resolved against `paths.project_root`. If the output folder exists, a timestamped sibling is created.

## Repository layout

Repository-owned datasets, historical model artifacts and experiment results are under `data/`, preserving their original relative paths. Generated output from the configurable runner remains in the external ReachU project folder by default. Historical READMEs are organized under `docs/` using their previous directory paths. Shared episode, cell, CSV, coverage and forward-validation modules live under `src/trajectory_cleanup`; historical scripts import them from the package. Historical scripts that previously used `build_training_dataset.py`, `refresh_coverage.py`, or `cross_validate_episode_features.py` as entry points can use the package modules `trajectory_cleanup.legacy_dataset`, `trajectory_cleanup.coverage`, and `trajectory_cleanup.cross_validation` instead.

## KNN-only training on v4 pattern labels

```powershell
python run.py train --config configs/truth_v4_knn.json
python run.py predict --config configs/truth_v4_knn.json --input "C:/path/new_trajectory.csv" --output "C:/path/new_predictions"
```

The preset trains only KNN on `Labeled v4/labels_pattern`, using `label=1` for suspicious and no application filter. Five grouped outer folds evaluate held-out trajectories; two grouped inner folds select the threshold using only each outer training portion. The full-fit bundle is saved under the configured external output directory. Its predictions on the same training records are in-sample. Predictions from a new trajectory require no labels; the predictor uses the saved training settings. If an output folder already exists, the pipeline creates a timestamped sibling and prints its path. To use a newly timestamped training run, set `paths.output_dir` to that folder for prediction. `training.methods` currently supports `["knn"]`; omit the setting for the existing all-method workflow.

## Hidden Markov model experiment

See [HMM_EXPERIMENT.md](HMM_EXPERIMENT.md) for the labeled-state HMM, grouped validation, its emission-only baseline, and training/prediction commands.
