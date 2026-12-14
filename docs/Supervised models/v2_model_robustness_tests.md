# Ground Truth v2: model robustness tests

These are retrospective tests on the **same journey** and the same v2 snapshot used in the supervised episode-feature comparison. They investigate sensitivity, not true device-location accuracy or performance on another journey. V2 marks selected jump-ending records; unmarked records are not independently verified. File order and timestamps can be unreliable. The episode features use future observations within each test block, so none of these tests measures real-time performance.

## 1. Paired block bootstrap of out-of-fold predictions

The prior five-fold, forward out-of-fold predictions cover 13,602 records and 58 v2-suspicious labels; the first 2,273 records were training-only. Within each fold, records are grouped into original consecutive location episodes. For each of 1,000 replicates, contiguous moving blocks of 10, 25, or 50 episodes are sampled with replacement **within each fold**, keeping each fold's episode count approximately fixed. The same drawn blocks are used for every model, allowing paired comparisons. The fitted models are not retrained in this bootstrap; these are fixed out-of-fold decisions. Seed: 42.

The 2.5th–97.5th percentile ranges below are bootstrap **sensitivity ranges**, not independently validated guarantees. They depend on block size and approximate assumptions about the dependence and comparability of blocks. This trajectory is nonstationary, positives are sparse and correlated, and a bootstrap cannot generate new independent journeys. Undefined metrics are omitted from their percentile calculations; the number of defined replicates is in `bootstrap_metrics.csv`.

| Block length | Model | Precision range | Recall range | F1 range |
|---|---|---:|---:|---:|
| 10 episodes | Naive Bayes | 13.2–54.6% | 33.3–68.3% | 19.1–57.8% |
| 10 episodes | Random forest | 8.0–100.0% | 53.3–92.4% | 14.5–93.5% |
| 25 episodes | Naive Bayes | 4.2–58.9% | 17.4–67.7% | 6.6–60.8% |
| 25 episodes | Random forest | 3.6–100.0% | 33.3–94.4% | 6.8–94.1% |
| 50 episodes | Naive Bayes | 3.9–61.9% | 13.6–68.0% | 6.4–63.1% |
| 50 episodes | Random forest | 3.3–100.0% | 28.6–95.3% | 6.2–94.4% |

For 25-episode blocks, the paired random-forest-minus-naive-Bayes F1 difference ranged from **−23.1 to +52.8 percentage points** across the 2.5th–97.5th percentiles. The wide range does not support a stable F1 winner on this journey. The corresponding recall difference was +13.3 to +31.0 points for these replicates; this is conditional on the existing labels, folds and resampling choices. Results for all four models and block lengths are in the CSVs.

## 2. Event-level detection on out-of-fold predictions

For this test, an event is defined mechanically as a **consecutive run of v2-suspicious rows in file order**. There are 23 such runs overall; 13 fall entirely inside the out-of-fold portion and are scored. An event is detected if at least one row in the run is flagged. The definition does not merge separated marks from the same physical excursion and does not establish event-level precision.

| Model | Fully scored runs detected | Records found within runs |
|---|---:|---:|
| Naive Bayes | 5 of 13 | 32 of 58 |
| Random forest | 7 of 13 | 46 of 58 |
| Episode tree | 10 of 13 | 55 of 58 |
| KNN | 3 of 13 | 3 of 58 |

The event metric and row recall answer different questions: flagging one row detects a run under this definition even if other rows in the run are missed.

## 3. Leave-one-run-out with an episode buffer

Each of the 23 positive runs is tested in turn. The run's episodes plus four episodes on each side are held out. Features for the earlier training side, later training side, and held-out window are generated separately, so no feature bridges a removed boundary. A model is fitted on the remaining earlier **and later** data and the held-out focal run is scored at threshold 0.5. This measures local pattern sensitivity, not forward-in-time generalization. Adjacent runs can be removed together by the buffer. Nearby unmarked-row counts are reported per test window; windows overlap, so those counts must not be summed as unique false positives.

| Model | Focal runs detected | Focal marked rows found |
|---|---:|---:|
| Naive Bayes | 19 of 23 | 40 of 71 |
| Random forest | 17 of 23 | 57 of 71 |
| Episode tree | 20 of 23 | 68 of 71 |
| KNN | 15 of 23 | 15 of 71 |

These scores use different training and test contexts from the forward folds and are not directly interchangeable with their percentages. They can benefit from later observations outside the held-out area.

## 4. Training-only threshold selection within each forward fold

Within each outer fold's training episodes, the earlier 75% of episodes is used to fit a candidate model and the later 25% is used as inner validation. Feature context is computed separately for inner training and validation. Threshold candidates are `0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90`. Select the highest validation F1, breaking ties toward the higher threshold. If validation has no positives or no threshold detects a positive, use 0.5. The model is then refitted on the full outer training block and evaluated at its selected threshold on the later outer test block.

| Model | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive Bayes | 36 | 75 | 22 | 13,469 | 32.43% | 62.07% | 42.60% |
| Random forest | 46 | 158 | 12 | 13,386 | 22.55% | 79.31% | 35.11% |
| Episode tree | 51 | 224 | 7 | 13,320 | 18.55% | 87.93% | 30.63% |
| KNN | 43 | 54 | 15 | 13,490 | 44.33% | 74.14% | 55.48% |

The KNN result is dominated by the final fold: **42 of its 43 detected rows** were found there, after a threshold of 0.05 was selected using a validation block containing 11 marked records. Two earlier validation blocks had no positives and therefore used the default threshold. With so few positives and related adjacent records, threshold selection can be unstable. It is not valid to select the best model from these results and call the same scores a final independent estimate.

## Next evaluation

The most informative next test is a separately reviewed journey, with its labels and any final test block kept untouched while selecting models, thresholds, feature definitions and run definitions. For example, compare the tuned KNN, fixed-threshold forest and Bayes using exactly the same independent records, and report both record- and pre-defined excursion-level performance. No independently labeled second journey was identified in the supplied project files for this run.

## Files and reproduction

- `bootstrap_metrics.csv`: per-model percentile ranges and counts of defined replicates.
- `bootstrap_paired_differences.csv`: forest-minus-Bayes paired ranges in fractional units.
- `event_detection.csv`: individual fully scored runs and detection by model.
- `leave_one_run_out.csv`: focal-run results and local unmarked counts; windows can overlap.
- `nested_threshold_folds.csv`, `nested_threshold_predictions.csv`: selected thresholds and outer-fold predictions.

Input v2 SHA-256: `19728e734b318658be4e42e4c6039d0fe39b36228e5baf17154e6561e19c0788`  
Input out-of-fold predictions SHA-256: `e373d3ff1f3ab4ba5396cd87f4aa8cd6b3c4936c045b514c4510263361de8141`

Run the [V2 cross-validation workflow](supervised_v2_episode_features_cv.md) first, then run:

```bash
python -m models.supervised.v2_robustness_tests
```

Use `--truth`, `--predictions`, and `--output-dir` to override the inputs and destination. The module also accepts `--bootstrap-replicates` and `--seed`.
