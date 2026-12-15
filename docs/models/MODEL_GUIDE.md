# Trajectory filtering models and methods

This guide documents the methods evaluated in the Truth v3 and v5 trajectory-cleanup comparisons. A positive decision means **suspicious / remove the record**. The references are inspection or rule-derived labels, not independent GPS truth.

## Input and feature construction

Records are processed separately per trajectory, in original file order. A location episode is a consecutive run with the same cell identifier, network, latitude and longitude. The 19 original episode features describe center distances, conservative circular separation, overlap, before/after support, duration, size, time gaps, implied speed and radius. Eight cell-context values (indoor and cell type) and eight unknown flags extend them to 35. Radius is used as supplied, without a network multiplier. The full dictionary is in [FEATURES.md](../FEATURES.md).

The selected Truth v3 feature experiment adds **is_first_record_of_episode** (1 for its first record; otherwise 0) to make a 36-column input. This is computed from the sequence, not from reference labels. Unlike the original model, a supervised estimator can distinguish the incoming transition's endpoint from other records in the same episode. It is useful for endpoint-oriented manual labels. The feature-set study found 40.41% manual-label F1 for HGB with 36 features versus 32.72% with 35; 17 features retained almost the same original F1 and are an alternative for simplicity. The 36-feature choice is empirically promising on v3, not a proven optimum for all methods or datasets.

## Histogram Gradient Boosting (HGB) — supervised

See the [detailed HGB explanation](HISTOGRAM_GRADIENT_BOOSTING_EXPLAINED.md) for histogram binning, feature design, fold-specific thresholds and results against final Truth v3.

HGB is an ensemble of decision trees trained **sequentially**. It starts with a baseline prediction, then adds small trees that reduce the current classification loss. It is not the same as Random Forest, whose individual trees are trained independently. For binary classification, the model combines tree contributions on a log-odds score; a logistic transformation gives a value in [0, 1].

The **histogram** part bins continuous feature values into a finite number of intervals before evaluating tree splits. This reduces the number of candidate split points and allows fast training on many records. Trees can combine spatial, timing and cell-context features nonlinearly: e.g., a large separation with short time gap and weak neighborhood support may be stronger evidence than any one measurement. In our data a first-record indicator lets the model focus on a transition endpoint. The learned rule depends on the training labels; it is not a hard physical velocity rule.

### Exact model settings

The implementation is scikit-learn's `HistGradientBoostingClassifier`, accessed through [ModelFactory](../../src/trajectory_cleanup/models.py) using [truth_v5.json](../../configs/truth_v5.json)'s established model parameters:

| Parameter | Value | Purpose |
|---|---:|---|
| max_iter | 100 | Maximum boosting iterations; binary task uses one tree per iteration. |
| learning_rate | 0.07 | Shrinks each tree contribution. |
| max_leaf_nodes | 31 | Limits individual tree complexity. |
| min_samples_leaf | 20 | Prevents very small leaves. |
| l2_regularization | 1 | Penalizes extreme leaf values. |
| early_stopping | false | Fixed training length; no automatic validation-based stopping. |
| class_weight | balanced | Weights the minority class more heavily in training. |
| random_state | 42 | Reproducible seed. |

A training-fold median imputer adds missingness indicators, preserving empty feature columns. Classification threshold is chosen from 0.025, 0.050, …, 0.975 by two inner trajectory-grouped folds, maximizing F1 on direct-manual validation rows; ties select the higher threshold. Fit uses all available v3 reference decisions (direct manual, inferred and rule-based). The outer test trajectories are excluded from both fitting and threshold choice. Balanced training scores are not calibrated probabilities.

The 36-feature run reproduced 83.25% precision, 26.68% recall and 40.41% F1 on the 362,608 directly reviewed v3 records (1,909 TP; 384 FP; 5,247 FN; 355,068 TN). Low recall and poor ranking on the dominant difficult trajectory remain limitations. A 36-feature result from Truth v5 is not an equivalent comparison.

## Remaining comparison methods

| Method | Learning | Inputs in the new v3 comparison | Fitting and decision |
|---|---|---|---|
| KNN | Supervised | 36 record features | Median imputation with indicators, robust scaling, 15 nearest training records, distance weighting. Positive-class vote is compared with training-only F1 threshold (0.05, 0.1, …, 0.9). Training examples are rows, including repeated episode observations. |
| Random Forest | Supervised | 36 record features | Median imputation with indicators, 60 decision trees, depth 18, minimum 10 samples per leaf, square-root random feature subset, balanced subsample class weights, seed 42. Averaged positive score uses an inner-fold F1 threshold. |
| Rare cluster (K-means) | Unsupervised | 35 episode features | Median imputation and robust scaling. Eight clusters, 10 initializations, seed 42. A cluster containing at most 5% of training episodes is suspicious. Every record inherits its episode cluster. The first-record flag is not added to episode clustering because it does not vary across episode representatives. |
| Clean Isolation Forest | Unsupervised | Eight clean episode features | Median imputation with indicators. 200 random isolation trees, seed 42. Negative score_samples is the anomaly score; training 95th percentile is cutoff. Keep the clean definition unchanged as a control. |
| Either tree model | Rule combination | RF and HGB flags | Suspicious if either tree flags the record (logical OR). No extra fit or threshold. |
| Both tree models | Rule combination | RF and HGB flags | Suspicious only if both trees flag the record (logical AND). No extra fit or threshold. |
| Truth v1 rules | Deterministic | Geometry, episode context, timing | Historical rule calculations applied with the supplied radius (multiplier 1 for this comparison); return patterns and plausible travel conditions. No fitting. |
| ReachU filter | Deterministic | Event attributes | Retain if cell_updated_flag is missing and apn_name is not ims (including missing APNs). The population is already application-filtered. No fitting. |

[Isolation Forest explanation](ISOLATION_FOREST_EXPLAINED.md) and [rare-cluster dictionary](RARE_CLUSTER_FEATURE_DICTIONARY.md) give more detail. HGB and Random Forest are distinct tree ensembles; KNN is not a tree model. Rare cluster and the rule baselines provide binary decisions, so they have operating points rather than continuous-score ROC AUC. Isolation Forest has a continuous anomaly score, not a calibrated probability.

### Why keep the unsupervised feature sets separate?

The first-record indicator was tested with a supervised model, not optimized for unsupervised anomaly detection. Adding it to an episode representative would produce a constant value. Duplicating episode locations into first and later record types would change the unit of clustering and the meaning of the rarity threshold. We therefore keep the original 35-feature episode rarity and eight-feature clean Isolation Forest definitions and refit them to the same folds. This distinguishes a controlled comparison on a common population from a claim that one feature set is optimal for every algorithm.

## Evaluation protocol and outputs

The new study is restricted to the same 23 newer application-filtered Truth v3 trajectories and 449,045 records as the original tree comparison: 362,608 direct-manual references, with 7,156 manual suspicious records; 10,095 suspicious across all references. The first dataset is excluded. All methods use the same trajectory groups in five outer folds, with preprocessing fitted only on training data; rule decisions are not trained. Score metrics (AUC, average precision) use held-out scores and the relevant reference scope; confusion counts use the actual fold-specific decisions. Retention and fixed 10-second/15-minute timestamp coverage are measured on the complete observed population. Missing/incorrect timestamps and location uncertainty prevent guaranteed physical accuracy. Since feature selection used this population, an untouched external test is needed.

Full-fit models are fitted after held-out evaluation with thresholds based on grouped validation of training data. Their predictions on these records are in-sample. Keep their CSVs separate from out-of-fold exports. Each trajectory receives labeled, retained and suspicious files and separate manual false-positive/false-negative files. The comparison CSV combines per-method flags for Trace. Models, feature definitions, settings, thresholds and metrics are retained for reproducibility.

## Other experiments

- [Hidden Markov Model](../HMM_EXPERIMENT.md): Gaussian state emissions with learned state-transition probabilities; tested on Truth v5. The tested HMM did not beat the emission-only classifier.
- [First-dataset attribute and context decision trees](../../models/first_dataset_filters/README.md): shallow explainable tree filters, including SQL export.
- [Feature engineering and simple filters](../../models/feature_engineering_v3/README.md): rule filters, permutation-based feature-group importance and feature-set experiments. PCA/feature selection are analyses, not standalone suspicious-label classifiers.
- [Earlier supervised comparisons](<../Supervised models/supervised_episode_models_v2.md>) and [robustness experiments](<../Supervised models/v2_model_robustness_tests.md>) retain earlier methods and their specific label populations.
