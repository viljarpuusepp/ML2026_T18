# Supervised episode-feature models and retained records

This folder contains outputs from four models trained on **all 15,875 records in Ground Truth v2** and applied back to that same dataset. These full-coverage results are **in-sample**: the models saw all 71 v2-suspicious labels during training. Their retained files must not be used to calculate independent accuracy or compared directly with the earlier out-of-fold scores. A separate journey is needed to assess generalization.

| Model | Retained | Flagged | Retained CSV |
|---|---:|---:|---|
| Categorical naive Bayes | 15,172 | 703 | `categorical_naive_bayes_retained.csv` |
| Random forest | 15,584 | 291 | `random_forest_retained.csv` |
| Episode decision tree | 14,666 | 1,209 | `episode_tree_retained.csv` |
| K-nearest neighbors | 15,813 | 62 | `knn_retained.csv` |

Each model also has a corresponding `_labeled.csv` containing all records. `model_suspicious` is that model's decision, with score threshold 0.5; `model_score` is an uncalibrated model score. The input's existing `suspicious` column is Ground Truth v2 and is preserved separately—it is not the new model decision. Retained files include only rows with `model_suspicious = False`, plus `prev_model_retained_step`, `prev_model_retained_timestamp`, `prev_model_retained_latitude`, and `prev_model_retained_longitude`. These predecessors connect consecutive retained rows and may bridge removed observations.

## Method

The 19 inputs are the rare-cluster episode features: neighbor center distances, minimum area separations, overlap and nearby support, episode size and duration, time gaps, minimum implied speeds, and supplied radius. Consecutive rows at the same cell, network and coordinates form an episode; features use both earlier and later episodes. Feature context for training and prediction is computed separately, over each complete input sequence. This is an **offline** method; the results differ in principle from cross-validation, where each test fold's context stopped at fold boundaries. Radii are used as supplied, with no 4G multiplier. Sectors are approximated as circles, and timestamps can be wrong or delayed.

The full-data models use the same configurations as the episode-feature cross-validation: forest (200 trees, leaf size 5, balanced subsampling), 15-neighbor distance-weighted KNN, depth-2 balanced tree and categorical naive Bayes using quantile-binned numeric features. Training-fitted imputation, missing indicators, scaling or binning are included in the saved model bundles. Rare-cluster membership and the v2 label are not model features. Feature definitions are in `../rare_cluster_results/FEATURE_DICTIONARY.md` and `episode_features.py`.

## Reuse the saved models on another CSV

Run both script files from the same folder. Python dependencies: pandas, NumPy, scikit-learn and joblib. The output directory must not exist. Only load model files you trust.

```powershell
python "C:\Run\ut\Machine Learning\ReachU\supervised_episode_models_v2\supervised_episode_models.py" `
  --models-dir "C:\Run\ut\Machine Learning\ReachU\supervised_episode_models_v2\models" `
  --input "C:\Run\ut\Machine Learning\ReachU\Data_track1.csv" `
  --output-dir "C:\Run\ut\Machine Learning\ReachU\new_model_results"
```

For training a new set, replace `--models-dir ...` with `--train <labeled-v2.csv>`. The script writes four trained bundles into the new output folder. `--input` may be the same file for in-sample results or a separate trajectory for prediction. `summary.json` includes input and training hashes; score differences can occur with different inputs, feature contexts, numerical representations, or library versions. Tested with scikit-learn 1.9.1. Semicolon-separated CSVs with decimal commas and ordinary comma-separated CSVs are supported; no previous-coordinate input fields are required.

Reapplying the models to `Data_track1.csv` was tested. Despite representing the same observations, tiny floating-point differences led to one changed naive Bayes flag and two changed KNN flags; forest and tree decisions matched. The four full-data files above use the v2 CSV itself.

## Out-of-fold retained records

The `out_of_fold/` folder provides one `_cv_retained.csv` for each model using the **previous forward cross-validation predictions**, rather than these full-data fits. Those files cover only the 13,602 records scored out of fold; their first 2,273 records have no out-of-fold predictions and are provided separately in `unscored_initial_records.csv`. They are absent because they were training-only, not because they were flagged. These files combine predictions from five separately fitted models, so they are evaluation artifacts rather than one model's full trajectory. Their `prev_cv_retained_*` fields are recalculated over the scored, retained subset and can bridge the unscored period or fold boundaries.

See `../supervised_v2_episode_features_cv/README.md` for the cross-validation confusion matrices, score tradeoffs and important limitations. V2 labels are manually marked ending records; unmarked records are not independently verified and model decisions are not proof of a location error.
