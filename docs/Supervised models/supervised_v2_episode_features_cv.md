**DISCLAIMER: this document was modified using AI**

# Supervised models using rare-cluster episode features

This experiment replaces the earlier record-attribute input set with the **19 spatial, episode and timing features** used in the rare-cluster experiment. Four supervised classifiers are trained on Ground Truth v2 and tested using the same five expanding, episode-aligned file-order folds as `supervised_v2_forward_cv`. The test steps and labels were checked to be identical across experiments. The comparison is descriptive because the same journey and folds have been used repeatedly.

## Pooled out-of-fold results

The initial 2,273 records (13 v2-suspicious) are training-only. The five later test folds contain **13,602 records**, including **58 v2-suspicious**. Counts below are pooled from individual out-of-fold predictions; positive means flagged suspicious.

| Model with episode features | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Categorical naive Bayes | 32 | 61 | 26 | 13,483 | 34.41% | 55.17% | 42.38% |
| Random forest | 46 | 117 | 12 | 13,427 | 28.22% | 79.31% | 41.63% |
| Depth-2 episode-feature tree | 55 | 390 | 3 | 13,154 | 12.36% | 94.83% | 21.87% |
| KNN | 3 | 5 | 55 | 13,539 | 37.50% | 5.17% | 9.09% |

TP = v2-suspicious and flagged; FP = v2-not-suspicious but flagged; FN = v2-suspicious but not flagged; TN = v2-not-suspicious and not flagged. Precision is undefined when no positive predictions are made, and recall is undefined when no positive ground-truth labels exist. Fold 1 contains no positive labels; other folds contain 2, 1, 11 and 44 respectively. The final fold therefore strongly influences pooled recall and F1.

For the previous record-attribute run on the same test records, naive Bayes had F1 7.42% and random forest 2.53%. These results demonstrate improved agreement on this particular evaluation, not proven performance on new journeys. In this run the tree uses episode features rather than network attributes; the Bayes input is numeric/discretized episode features rather than a mix of numeric and categorical attributes. All reported differences reflect the full pipelines, not only a single controlled feature change.

## Features and procedure

An episode is a consecutive run with the same cell ID, network and coordinates. Features include previous/next great-circle center distances; previous/next minimum circular-area separations using the supplied outer radii; neighbor-to-neighbor separation; overlap indicators; the fraction of up to four neighboring episodes that overlap; log episode size and duration; gaps and indicators for nonpositive or invalid timing; minimum implied speeds; and the supplied radius. The shared [episode feature code](../../src/trajectory_cleanup/episode_features.py) defines the calculations. No 4G multiplier is used; sectors are approximated as circles. Labels are record-level and model training weights rows, so a long episode can contribute many correlated rows with identical features.

Features are constructed independently for each training and test partition. Fitting and preprocessing never use the test block, and no episode crosses the boundary. **Future episodes within each partition are used**, so this is an offline evaluation rather than a real-time prediction test. Training-fitted median imputation (with missing indicators) and robust scaling are used for the forest, KNN and tree. Categorical naive Bayes uses training-fitted median imputation, missing indicators and quantile bins. Fixed threshold = 0.5; no model or threshold tuning was performed in this run.

KNN uses 15 distance-weighted neighbors; the forest has 200 trees, minimum leaf 5 and balanced subsampling; the tree is depth 2 with balanced class weights; Bayes uses alpha 1 and up to five bins. Cluster membership and rare-cluster flags are **not** inputs—only the underlying episode features are used. Ground Truth v2 labels are not features.

## Caveats

V2 labels mark selected jump-ending records; unmarked records are not independently confirmed valid. F1 and recall measure agreement with that reference, not physical accuracy. The repeated use of this same dataset and its small, clustered positive sample means the result is not independent validation. Timestamps and file order may be unreliable or delayed. Evaluate chosen models on a separate reviewed journey before deployment and consider both recall and valid-record removals.

## Files

- `fold_metrics.csv`, `pooled_metrics.csv`: counts and scores by fold and pooled.
- `out_of_fold_predictions.csv`: fold, step, truth label and four model scores and flags.
- `summary.json`: run parameters and input SHA-256.

This evaluation does not fit or save a final production model and does not generate a full-data retained trajectory.

## Reproduction

From the repository root after installation, run:

```bash
python -m trajectory_cleanup.cross_validation_modified
```

The default config points at the saved V2 labels and a fresh output directory under `artifacts/reruns/`. Override the input and destination with `--input` and `--output-dir`.
