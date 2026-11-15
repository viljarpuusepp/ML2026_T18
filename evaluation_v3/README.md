# Evaluation on v3 labels (ML pipeline and evaluation)

Re-run of the five-method comparison on the v3 labeled files (`Gound truth/GTruth_v2_manual/Labeled/*/*_labeled.csv`, 23 trajectories, 449,045 records, 8,642 suspicious; 364,941 records manually labeled, 84,104 assumed not suspicious). The reference is the `suspicious` column. These numbers measure agreement with the labels, not physical accuracy.

## Protocol
- Features: the existing episode features (`episode_features.py`) plus the Isolation Forest features, built per trajectory.
- Outer CV: 8 trajectory-grouped folds balanced by positive count; every trajectory is tested exactly once by models that never saw it.
- Thresholds are chosen **inside the training trajectories only** (3 inner grouped folds, best F1 on labeled rows) for rare cluster (max cluster share), Isolation Forest (score quantile), KNN and random forest (probability). "Default" rows keep the original settings (5% cluster share, 95th percentile).
- KNN and random forest train at episode level with negatives subsampled to 40,000; predictions are expanded to records and scored at record level.
- Metrics use manually labeled records; positive class = suspicious. CIs are a bootstrap over trajectories (2,000 resamples).
- Event level: an event is a run of consecutive suspicious records; it is detected if at least one record in it is flagged. Alert precision is the share of flagged runs that overlap a true event.

## Results (pooled, labeled records)
See `results/summary_table.csv`, `pooled_metrics.csv`, `per_trajectory_metrics.csv`, `event_level_metrics.csv`, `bootstrap_ci_trajectory_level.csv` and the three PNGs.

Key points
1. Trajectory e_6621 holds 5,592 of 8,642 positives (65%). Pooled scores are dominated by it. Every model scores poorly on it when held out (supervised F1 about 0.13). Excluding it, random forest reaches F1 0.54 and KNN 0.44 against 0.31 for Truth v1.
2. Per-trajectory (16 trajectories with at least 20 positives), median F1: random forest 0.67, KNN 0.52, Truth v1 0.33, rare cluster (tuned) 0.24, ReachU filter 0.02, Isolation Forest about 0.
3. Rare cluster has high event recall (92%) but very low precision (5-7%); it flags 12-35% of records. Isolation Forest detects almost no labeled events (4-6%).
4. Confidence intervals are wide (e.g. random forest F1 0.22-0.63); the pooled ranking between Truth v1, random forest and KNN is not statistically settled.
5. The earlier "fold 2 collapse" is explained by label concentration: a fold either contains e_6621 or it does not.

## Reproduce
```
pip install numpy pandas scikit-learn scipy matplotlib
python build_v3.py "<repo>/Gound truth/GTruth_v2_manual/Labeled" data
python run_eval.py
python analyze.py
```
(`episode_features.py` is copied unchanged from `truth_v2_model_comparison/`.) Random seeds are fixed. Runtime is about 5 minutes on 2 cores.
