# Rare-cluster trajectory results

## Run and result

This report covers `cluster_rare_trajectory.py` tested on `data_mod.csv` and compared afterward with `ground_truth_v2_labeled.csv`. It covers the ground-truth snapshot containing 71 records labeled suspicious. The standalone script's predictions were checked record by record against the earlier experiment and matched all 15,875 decisions.

- Input records: **15,875**.
- Flagged by the rare-cluster rule: **1,852**.
- Retained: **14,023**.
- On the later holdout block, **53 of 55** v2-suspicious records were flagged: **96.36% recall**.
- The two v2-suspicious records not flagged were steps **13275** and **13277**.

## How the script works

Consecutive records with the same cell ID, network and coordinates are grouped into episodes. The episode-aligned first 70% of source rows is used for training: 11,134 records in 1,631 episodes. The later block starts at step 11135 and contains 4,741 records in 933 episodes. Feature context is computed separately in the two blocks; previous and later episodes within a block may be used.

The 19 inputs describe distances to neighboring episodes, minimum separations after accounting for supplied radii, overlaps, neighborhood support, episode size and duration, time gaps, implied minimum speeds, and radius. Magnitudes use `log1p` where appropriate. Missing features receive training-median imputation with missingness indicators, followed by robust scaling fitted on the training episodes. The supplied radii are used directly; circular uncertainty areas approximate all geometry types. No 4G multiplier is applied.

A K-means model (`n_clusters=8`, `n_init=10`, `random_state=42`) is fitted to training episodes. A cluster is classified as rare when it contains no more than 5% of training episodes; all rows belonging to an episode assigned to a rare cluster are flagged. The 5% threshold applies to each cluster, not the total flagged fraction of rows. Ground Truth v2 labels are not used in the script or to fit the model. The model is fitted anew on each input file; it is not saved.

## Comparison with Ground Truth v2

Positive means the record is flagged suspicious. TP is a flagged v2-suspicious record; FN is a retained v2-suspicious record; FP is a flagged v2-not-suspicious record; TN is a retained v2-not-suspicious record.

| Block | Records | TP | FN | FP | TN | Recall | Precision | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 11,134 | 16 | 0 | 1,576 | 9,542 | 100.00% | 1.01% | 85.85% |
| Holdout | 4,741 | 53 | 2 | 207 | 4,479 | 96.36% | 20.38% | 95.59% |
| All records | 15,875 | 69 | 2 | 1,783 | 14,021 | 97.18% | 3.73% | 88.76% |

Recall = TP / (TP + FN); precision = TP / (TP + FP); accuracy = (TP + TN) / all records. On the holdout, 95 of 1,227 observed 10-second timestamp intervals had no retained record. This uses original timestamps, which may be wrong; it is not a real-world coverage guarantee.

The rare-cluster rule was chosen after comparing it with the distance-from-center rule on this same holdout. Consequently, the holdout results are informative for this dataset but are not an unbiased final estimate of the selected rule's performance. A separate journey or untouched time block is needed for an independent evaluation. Training and full-dataset figures include records used to fit the model and should not be treated as out-of-sample estimates.

## Interpretation

V2 marks the ending record of manually selected jumps and treats other records as not suspicious; those remaining records have not all been independently verified. The algorithm flags whole episodes, so it can flag multiple records where v2 marks only one. An FP means disagreement with v2, not proof the record is physically correct; a cluster flag is a decision to review, not proof of error. Time values may be delayed or incorrect, and file order is not a verified arrival clock. The workflow uses future episode context, so it is an offline method.

## Reproduce and output

```powershell
python "C:\Run\ut\Machine Learning\ReachU\cluster_rare_trajectory.py" `
  --input "C:\Run\ut\Machine Learning\ReachU\data_mod.csv" `
  --output-dir "C:\Run\ut\Machine Learning\ReachU\rare_cluster_results"
```

Choose an output directory that does not yet exist. The script produces `cluster_labeled.csv`, `cluster_retained.csv`, and `model_summary.json`. Its `cluster_suspicious` field contains the decision. Use `prev_cluster_retained_latitude` and `prev_cluster_retained_longitude` for plotting retained-record connections; such lines can bridge removed observations. The previously generated retained file with equivalent decisions is `episode_clustering_truth_v2\cluster_retained.csv`.

Input SHA-256: `e52ccfeabefd1405fc05282c2406c603bdf38a220b77218a7dd92728d430cf27`  
Ground Truth v2 SHA-256: `19728e734b318658be4e42e4c6039d0fe39b36228e5baf17154e6561e19c0788`
