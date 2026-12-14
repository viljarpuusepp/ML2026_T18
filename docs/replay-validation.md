**DISCLAIMER: The contents of this file were authored by a human, but reworded and cleaned up by AI**

# Replay and refactor validation

## Overview

| Workflow | Old-script rerun vs. refactored rerun | Historical archive |
|---|---|---|
| Truth V1 labeling | Run and comparison commands recorded below. | The original reference and checksum are documented in the repo. |
| Truth V2 supervised models, CV, and robustness tests | Supervised decision counts matched. The remaining random forest score differences were at floating-point precision. CV flags matched. | Both reruns showed larger score differences against the archive. The supervised KNN reruns flagged two additional steps. |
| V2–V3 comparison | Prepared features, saved predictions, and evaluation CSVs matched byte for byte. Timing-related reports and the rare-cluster model file differed. | Both reruns differed from the archive in the same 17 shared files. Some confusion counts changed. |
| Truth V3 comparison | Saved predictions matched. Both provenance CSVs matched by row key, and the rare-cluster model file differed at byte level. | After aligning rows, the refactor differed from the archive on 5 MLO rows and 18 MTO rows. The old-script rerun showed the same substantive pattern. |
| Teammate V4 comparison | Prepared arrays, saved predictions, and evaluation CSVs matched. The prepared NPZ differed only in ZIP metadata. | Both reruns differed from the archive in evaluation files and predictions. |
| Truth V5 comparison | Saved predictions and evaluation CSVs matched byte for byte. Dataset CSV values and prepared arrays matched. | Both reruns differed from the archive in ensemble predictions and evaluation CSVs. |


## Integration testing conclusion

V2–V3, V3, V4, and V5 passed the integration checks for saved predictions and evaluation results. The only CSV with changed values between the old-script and refactored reruns was the V2–V3 runtime report, and those values were timings. Both reruns differed from the historical archive on some predictions and metrics.

This check covers the saved outputs. Reloaded-model behavior was left unchecked where bundles differed. JSON and Markdown differences were recorded at byte level, and the archive-only V3 `previous_vs_v3_labels.csv` was outside the replay. V1 and standalone V2 are documented separately below.

## Follow-up PR review (15 December 2026)

Independent checks against the supplied rerun archives confirmed matching old-script and refactored prepared arrays and predictions for V2-V3, V3 and V4, and matching standalone V2 pooled CV metrics. Only the old-script V5 replay archive was supplied for this follow-up; the refactored V5 replay equivalence above is the original author's reported validation. The corrected V5 preparation was separately rerun across all 23 trajectories and reproduced every historical prepared array. The historical V1 factor of 2 reproduced the archived record flags, while current labeling defaults to 1.

The supplied V2-V3 refactored replay has a concatenated runtime environment JSON file. The corrected summary renderer was tested using the valid old-script replay metadata; the current benchmark opens a new metadata file exclusively. Historical archived results are preserved.

## Path setup

From the refactored repo root, set these once in your terminal. Enter the absolute paths to the extracted original checkout and the run root when prompted. For reruns, press Enter to use `artifacts/reruns` under that root, or enter its absolute path. The repository's archived references are under `artifacts/originals/`, and replay launchers are under `production/rerun_scripts/`. Use a fresh work directory when starting another old-script replay.

```bash
REPO_ROOT="$PWD"

printf 'Original repo directory (absolute path): '
IFS= read -r ORIGINAL_REPO

PRODUCTION_DIR="$REPO_ROOT/production"

printf 'Run directory (absolute path): '
IFS= read -r RUN_ROOT

ARCHIVE_DIR="$REPO_ROOT/artifacts/originals"
RUN_ARTIFACTS="$RUN_ROOT/artifacts"
printf 'Reruns directory [%s/reruns]: ' "$RUN_ARTIFACTS"
IFS= read -r RERUNS_DIR
RERUNS_DIR="${RERUNS_DIR:-$RUN_ARTIFACTS/reruns}"
REPORTS_DIR="$RUN_ROOT/comps"
V2_LABELS="$REPO_ROOT/data/labels/GTruth_v2_manual/Labeled"
PYTHON_SRC="$REPO_ROOT/src"
V2_OLD="$RERUNS_DIR/v2_replay_oldscript"
V2_NEW="$RERUNS_DIR/v2_replay"
V2_CV="Supervised models/supervised_v2_episode_features_cv"

compare_runs() {
  python3 "$REPO_ROOT/compare_run_contents.py" --zip-details \
    "$1" "$2" "$3" --output-dir "$REPORTS_DIR/$4"
}
```

## Comparison reports

`comps.zip` contains archive vs. old-script, archive vs. refactor, and old-script vs. refactor reports. These counts come from `old_rerun_vs_refactored.txt` in each folder.

| Workflow | Report folder in `comps.zip` | Identical bytes | Different bytes | Contents match / differ / unchecked | Refactor only |
|---|---|---:|---:|---:|---:|
| V2–V3 | `comps/v2v3comp_combined_diffs2/` | 549 | 4 | 0 / 1 / 3 | 1 |
| V3 | `comps/v3_combined_diffs2/` | 785 | 3 | 2 / 0 / 1 | 52 |
| V4 | `comps/v4_combined_diffs2/` | 289 | 27 | 25 / 0 / 2 | 70 |
| V5 | `comps/v5_combined_diffs4/` | 1705 | 26 | 25 / 0 / 1 | 48 |

The content counts break down the byte-different files. No byte comparisons were unavailable, and no files appeared only in the old-script reruns. Archive `.7z` files and the extracted directories are separate entries in the archive reports.

## Truth V1 labeling

`docs/labels/GROUND_TRUTH_v1.md` records the reference, checksum, inputs, and labeling rules. `docs/labels/labeling_logic.md` explains the 4G radius multiplier. The input is `data/labels/data_mod.csv`, and the builder is under `src/labeling/`.

<details>
<summary>Build and compare V1 labels</summary>

```bash
PYTHONPATH="$PYTHON_SRC" python3 -m labeling.trajectory_results_network_accuracy_build \
  --radius-multiplier-4g 2 \
  --output "$RERUNS_DIR/v1_replay/trajectory_results_network_accuracy"

python -c 'import pandas as pd, sys; a,b=map(pd.read_csv,sys.argv[1:]); assert a.step.equals(b.step) and a.suspicious.equals(b.suspicious)' \
  "$REPO_ROOT/data/labels/Labels v1 - trajectory_results_network_accuracy/Truth_v1_labeled_trajectory.csv" \
  "$RERUNS_DIR/v1_replay/trajectory_results_network_accuracy/labeled_trajectory.csv"
```

</details>

## Truth V2 supervised models

The labeling script was unavailable. Both reruns used the saved `ground_truth_v2_labeled.csv` with 15,875 records and 71 manually marked jump endpoints. Both used scikit-learn 1.9.1, the version recorded in the archive.

The commands below regenerate the refactored standalone V2 outputs. The comparisons assume the earlier old-script outputs are already under `$V2_OLD`.

<details>
<summary>Train and run the full-fit models</summary>

```bash
V2_MODELS="Supervised models/supervised_episode_models_v2"

PYTHONPATH="$PYTHON_SRC" python3 -m models.supervised.v2_supervised_episode_models \
  --train "$V2_LABELS/ground_truth_v2_labeled.csv" \
  --input "$V2_LABELS/ground_truth_v2_labeled.csv" \
  --output-dir "$V2_NEW/$V2_MODELS"

diff -rq "$ARCHIVE_DIR/$V2_MODELS" "$V2_OLD/$V2_MODELS"
diff -rq "$ARCHIVE_DIR/$V2_MODELS" "$V2_NEW/$V2_MODELS"
diff -rq "$V2_OLD/$V2_MODELS" "$V2_NEW/$V2_MODELS"
```

</details>

The two reruns had identical decision counts. Only the two random forest CSVs and `summary.json` differed at byte level. Against either rerun, the archive differed in all eight labeled and retained CSVs, all four Joblib files, and `summary.json`. The archive also contains `out_of_fold/`. Its generation code could not be located. The original prediction example is in `docs/Supervised models/supervised_episode_models_v2.md`.

| Check | Archive vs. either rerun | Old script vs. refactor |
|---|---|---|
| Logged timing features | Max `8.88e-16` | `0` |
| Random forest scores | Max `0.004978` labeled, `0.004800` retained | Max `2.22e-16` labeled, `1.11e-16` retained |
| Naïve Bayes / episode tree scores | Max `1.36e-20` / `0` | `0` |
| KNN scores | Max `6.90e-7` labeled, `3.55e-7` retained on shared rows | `0` |
| KNN decisions | Both reruns flagged steps `13277` and `13278` (`62 → 64`). Step `13279` now follows `13274`, changing its predecessor timestamp and coordinates. | Identical |

<details>
<summary>Run and compare V2 cross-validation</summary>

```bash
PYTHONPATH="$PYTHON_SRC" python3 -m trajectory_cleanup.cross_validation_modified \
  --input "$V2_LABELS/ground_truth_v2_labeled.csv" --output-dir "$V2_NEW/$V2_CV"

diff -rq "$ARCHIVE_DIR/$V2_CV" "$V2_OLD/$V2_CV"
diff -rq "$ARCHIVE_DIR/$V2_CV" "$V2_NEW/$V2_CV"
```

</details>

The archive differed from both reruns in `out_of_fold_predictions.csv` and `summary.json`. The flags matched across all three runs.

| CV model | Max absolute score delta vs. archive | Max absolute score delta between reruns |
|---|---:|---:|
| Random forest | `0.004998` | `2.22e-16` |
| KNN | `0.049389` | `0` |
| Categorical naïve Bayes | `2.22e-16` | `0` |
| Episode tree | `0` | `0` |

<details>
<summary>Run and compare V2 robustness tests</summary>

```bash
V2_ROBUSTNESS="Supervised models/v2_model_robustness_tests"

PYTHONPATH="$PYTHON_SRC" python3 -m models.supervised.v2_robustness_tests \
  --truth "$V2_LABELS/ground_truth_v2_labeled.csv" \
  --predictions "$V2_NEW/$V2_CV/out_of_fold_predictions.csv" \
  --output-dir "$V2_NEW/$V2_ROBUSTNESS"

diff -rq "$ARCHIVE_DIR/$V2_ROBUSTNESS" "$V2_OLD/$V2_ROBUSTNESS"
```

</details>

`nested_threshold_predictions.csv` differed from the archive.

| Robustness score | Delta vs. archive, min to max | Old script vs. refactor, min to max |
|---|---:|---:|
| Categorical naïve Bayes | `−8.47e-22` to `2.22e-16` | `0` |
| Random forest | `−0.004964` to `0.004998` | `−2.22e-16` to `2.22e-16` |
| KNN | `−0.049389` to `5.77e-15` | `0` |

## V2–V3 comparison using the V2 reference

The pipeline builds the dataset, adds the first trajectory, prepares features, trains models, exports results, computes provenance metrics, verifies outputs, benchmarks methods, and writes the summary.

The original `v2v3.py` launcher stages the archived dataset in `$RERUNS_DIR/v2_comparison_input/dataset` unless you supply an already extracted dataset.

<details>
<summary>Run the original replay and compare the three runs</summary>

```bash
python3 "$PRODUCTION_DIR/rerun_scripts/v2v3.py" \
  --repo "$ORIGINAL_REPO" --work "$RERUNS_DIR/v2v3_oldscript_replay"

PYTHONPATH="$PYTHON_SRC" python3 -m model_comparisons.run_comparison \
  --version v2 --dataset "$RERUNS_DIR/v2_comparison_input/dataset" \
  --root "$RERUNS_DIR/v2v3comp_replay/truth_v2_model_comparison_v3_with_first"

NAME="truth_v2_model_comparison_v3_with_first"
compare_runs "$ARCHIVE_DIR/$NAME" "$RERUNS_DIR/v2v3_oldscript_replay/data/$NAME" \
  "$RERUNS_DIR/v2v3comp_replay/data/$NAME" v2v3comp_combined_diffs2
```

</details>

Prepared features, saved predictions, agreement, coverage, and provenance metrics matched byte for byte. Remaining differences were the runtime CSV, runtime environment JSON, `SUMMARY.md`, the rare-cluster bundle, and a refactor-only `.Rhistory` file.

Both archive comparisons found the same 17 byte-different shared files. The archive and both reruns also record different rare-cluster IDs and cluster sizes. The counts below are rerun minus archive for `all_labels`.

| Scope and model | ΔTP | ΔFP | ΔFN | ΔTN |
|---|---:|---:|---:|---:|
| Out of fold, rare cluster | 0 | −466 | 0 | +466 |
| Full fit, KNN | +1 | +4 | −1 | −4 |

The rare-cluster change was in fold 3, with 392 of the 466 fewer false positives in the manual-label subset. The KNN counts are for the in-sample fit.

## Truth V3 comparison

<details>
<summary>Run the original and refactored V3 workflows and compare</summary>

```bash
NAME="truth_v3_model_comparison"
V3_OLD_WORK="$RERUNS_DIR/v3_oldscript_replay"
V3_NEW="$RERUNS_DIR/v3comp_replay/$NAME"

PYTHONPATH="$PRODUCTION_DIR" python3 -m rerun_scripts.replay_truth_v3_model_comparison \
  --repo "$ORIGINAL_REPO" --work "$V3_OLD_WORK"

PYTHONPATH="$PYTHON_SRC" python3 -m model_comparisons.run_comparison \
  --version v3 --root "$V3_NEW" --provenance-root "$V3_NEW/inputs"

compare_runs "$ARCHIVE_DIR/$NAME" "$V3_OLD_WORK/data/$NAME" "$V3_NEW" v3_combined_diffs2
```

</details>

The reruns reused the archived dataset and prepared arrays. Saved predictions matched. Both provenance CSVs matched after aligning by scope, method, and label origin, with trajectory ID included for `metrics_by_trajectory_and_origin.csv`. The rare-cluster bundle differed in bytes, and the refactor staged extra files under `inputs/`.

Against the archive, the refactor differed on 5 label-origin rows and 18 trajectory-and-origin rows. Both reruns reduced one false-positive aggregate from 157,982 to 157,110. The earlier `cell_context_unknown_comparison` run was unavailable, so the default replay omits the historical `SUMMARY.md` and `previous_vs_v3_labels.csv`.

## Teammate V4 unsupervised comparison

The model comparison uses existing V4 labels for evaluation. To regenerate the labels separately, open `labels.ipynb` and run the imports and the cells that define `read_csv`, `label_patterns`, `label_transitions`, and `label_files`. Then run the cell below. The source directory should contain the original trajectory CSVs directly. The notebook originally used `Reach-U trajectory cleanup ML project v3/`.

<details>
<summary>Optional V4 label generation</summary>

```python
source_dir = Path(input("Original trajectory CSV directory: ")).expanduser()
output_dir = Path(input("New directory for V4 labels: ")).expanduser()

if not source_dir.is_dir() or not any(
    path.is_file() for path in source_dir.glob("*.csv")
):
    raise ValueError(f"No trajectory CSVs found in {source_dir}")

output_dir.mkdir(parents=True, exist_ok=False)
for folder, label_function in (
    ("labels_pattern", label_patterns),
    ("labels_transitions", label_transitions),
):
    destination = output_dir / folder
    destination.mkdir()
    label_files(source_dir, destination, label_function)
```

</details>

This writes one CSV per input trajectory in each label directory. Compare those CSVs with the corresponding archived V4 label files. This is a separate check from the model rerun below.

<details>
<summary>Run the original and refactored V4 workflows and compare</summary>

```bash
NAME="teammate_v4_unsupervised"
V4_OLD_WORK="$RERUNS_DIR/v4_oldscript_replay"
V4_NEW="$RERUNS_DIR/v4comp_replay/$NAME"

PYTHONPATH="$PRODUCTION_DIR" python3 -m rerun_scripts.replay_teammate_v4_unsupervised \
  --repo "$ORIGINAL_REPO" --work "$V4_OLD_WORK"

PYTHONPATH="$PYTHON_SRC" python3 -m model_comparisons.run_comparison --version v4 --root "$V4_NEW"

compare_runs "$ARCHIVE_DIR/$NAME" "$V4_OLD_WORK/data/$NAME" "$V4_NEW" v4_combined_diffs2
```

</details>

Predictions and all three evaluation CSVs matched byte for byte. The audit and 23 source CSVs matched in values. All 11 prepared arrays matched, with one ZIP `create_system` byte difference per member (`03 → 00`). The rare-cluster bundle and model metadata remained content-unchecked. The notes record a metadata timing difference, and the refactor also staged `inputs/`.

Both reruns differed from the archive in evaluation CSVs, predictions, fold archives, and model files. The refactored prepared NPZ matched the archive byte for byte.

## Truth V5 comparison

The reports use the completed old-script rerun. Set `V5_OLD_WORK` to a fresh folder if rerunning from scratch, and use that same folder in the comparison. If the V5 configuration points to a V4 run, update that input path too.

<details>
<summary>Run the original and refactored V5 workflows and compare</summary>

```bash
NAME="truth_v5_model_comparison"
V5_OLD_WORK="$RERUNS_DIR/v5_oldscript_replay"
V5_NEW="$RERUNS_DIR/v5comp_replay/$NAME"

PYTHONPATH="$PRODUCTION_DIR" python3 -m rerun_scripts.replay_truth_v5_model_comparison \
  --repo "$ORIGINAL_REPO" --work "$V5_OLD_WORK"

PYTHONPATH="$PYTHON_SRC" python3 -m model_comparisons.run_comparison --version v5 --root "$V5_NEW"

compare_runs "$ARCHIVE_DIR/$NAME" "$V5_OLD_WORK/data/$NAME" "$V5_NEW" v5_combined_diffs4
```

</details>

Full-fit and out-of-fold predictions, evaluation CSVs, and shared Joblib files matched byte for byte. Values matched in the audit and 23 source CSVs. All 12 prepared arrays matched, with the same ZIP `create_system` change as V4. The only content-unchecked difference was `ensemble_run/metadata.json`. The refactor staged 48 files under `inputs/`.

Both reruns differed from the archive in four evaluation CSVs, ensemble folds and predictions, and both serialized ensemble models. The refactored prepared NPZ matched the archive byte for byte, and the old-script NPZ matched at array level.
