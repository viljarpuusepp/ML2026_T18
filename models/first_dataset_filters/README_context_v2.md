# Context-feature filter model (ground truth v2)

Owner: Ibrahim Alibayov (feature engineering, rule-based baseline)

## Why
The first model (`train_attribute_filter.py`, see `README.md`) used only a record's own
columns and was trained on ground truth v1. Viljar's hand-labelled ground truth v2 marks
71 records as suspicious (23 separate events). The first model catches only 2 of them.
Following the instructor's advice, this model adds **context features** and compares two
ways to compute them: with and without sorting the data.

## How to run
From the repository root:

```bash
pip install -e ".[plots]" duckdb
python models/first_dataset_filters/train_context_filter.py
```

The script reads `data/labels/GTruth_v2_manual/Labeled/ground_truth_v2_labeled.csv` and, as a
reference, Viljar's `artifacts/originals/Unsupervised models/rare_cluster_results/cluster_labeled.csv`.
It writes new runs to `artifacts/reruns/first_dataset_filters/results_v2/`, or to the path passed with `--output`. Existing output directories get a timestamped sibling. The committed `results_v2/` directory remains the historical reference. It never changes the input files.

To check that the generated SQL removes exactly the same records as the Python trees
(optional, needs `pip install duckdb`):

```bash
python models/first_dataset_filters/verify_sql_filters.py --results artifacts/reruns/first_dataset_filters/results_v2
```

Use the exact output directory printed by the training script (including any timestamp suffix). Omit `--results` to verify the committed historical results. All three filters matched in the original experiment.

## Feature sets (same tree for all three)
- **A: single row.** The record's own network attributes (`server`, `message_name`,
  `apn_name`, ...), as in the first model.
- **B: no sorting.** A + features from grouping records into time buckets (1 s and 10 s):
  distance from the record's cell to the median location of the bucket, the largest
  such distance in the second, number of cells, and this cell's share of the records.
  A database computes these with `GROUP BY`, without ordering rows, so late or
  unsorted data is fine as long as the records of that second have arrived.
- **C: sorted.** A + features from the previous 1-3 records: distance, time gap,
  speed, same cell, network change. Needs `ORDER BY timestamp`. Uses past records only.

## Method
- **Labels:** ground truth v2 (`suspicious`), used only to train and to score.
- **Tree:** depth 3, at least 5 rows per leaf, remove a record when at least half of the
  training rows in its leaf are suspicious. These settings were **fixed in advance, not
  tuned**: the training part has only 16 suspicious records.
- **Evaluation 1, time split:** first 70% to train, last 30% to test (test starts at step
  11113, as before).
- **Evaluation 2, leave one day out:** each day is scored by a tree trained on the other
  days. This uses all 71 suspicious records, not only the 55 in the test part.
- **Events:** consecutive suspicious records count as one event. One event on Dec 27
  has 40 records, so record-level recall can look better than it is. Both are reported.

## Results

Time split (test part: 4,763 rows, 55 suspicious rows, 11 events):

| Method | Rows removed | Normal removed | Precision | Recall | Events caught |
|---|---|---|---|---|---|
| Existing filter (flag IS NULL AND apn <> 'ims') | 2,927 | 2,888 | 0.01 | 0.71 | 8 / 11 |
| First model (tree on v1) | 87 | 85 | 0.02 | 0.04 | 2 / 11 |
| Rare clusters (Viljar, unsupervised, uses future) | 260 | 207 | 0.20 | 0.96 | 9 / 11 |
| **A: single row** | 1 | 0 | 1.00 | 0.02 | 1 / 11 |
| **B: no sorting** | 46 | 3 | 0.93 | 0.78 | 4 / 11 |
| **C: sorted** | 36 | 0 | 1.00 | 0.65 | 5 / 11 |

Leave one day out (all 15,875 rows, 71 suspicious rows, 23 events):

| Method | Rows removed | Normal removed | Precision | Recall | Events caught |
|---|---|---|---|---|---|
| Existing filter | 10,406 | 10,351 | 0.005 | 0.78 | 20 / 23 |
| First model (tree on v1) | 408 | 406 | 0.005 | 0.03 | 2 / 23 |
| Rare clusters | 1,852 | 1,783 | 0.04 | 0.97 | 21 / 23 |
| **A: single row** | 4 | 3 | 0.25 | 0.01 | 1 / 23 |
| **B: no sorting** | 63 | 7 | 0.89 | 0.79 | 16 / 23 |
| **C: sorted** | 53 | 3 | 0.94 | 0.70 | 16 / 23 |

Learned filters (trained on the first 70%; full SQL in `results_v2/sql_filter_*.sql`):

```text
B (no sorting): remove if the record is more than 17.1 km from the median location
                of all records in the same second
C (sorted):     remove if the record is more than 18.3 km from the previous record
                AND the implied speed is above about 1.2 million km/h
                (in practice: a big jump within a few milliseconds)
A (single row): remove if message_name = '5GMM-SEC-MODE-CNTRL' AND server = 'W-AMF2'
```

## What this shows
- Single-row attributes cannot find the v2 records. Context is needed.
- Both context versions keep almost all normal records (3-7 wrongly removed out of
  ~15,800) and catch about 70-80% of the suspicious records.
- The no-sorting version (B) does as well as the sorted one (C). That fits Reach-U's
  requirement that the filter works on late, unsorted data.
- Rare clusters catch more events but remove 25-30 times more normal records.

## Limitations
- **Labels and features are close.** v2 was made by clicking on visible jumps on a map,
  and B and C measure jumps. High scores partly repeat how the labels were made.
  Real proof would need locations checked against GPS or confirmed by Reach-U.
- **Few events.** 23 events in total, 11 in the test part, one of them 40 records long.
  One event more or less changes the numbers a lot.
- **Choices were not fully blind.** Settings were fixed before training, but the feature
  list was designed after a quick look at the v2 labels over the whole period.
- **Missed records.** In the test part, 9 suspicious records are missed by both B and C:
  small jumps (5-9 km), jumps with a long time gap (8 s to 5 min), and three 20 km jumps
  about 0.3 s apart. C's speed threshold (about 1.2 million km/h) is very high because
  the training part only had millisecond jumps, so C misses those three.
- **Bucket edges:** a jump that crosses a second boundary lands in a different bucket and
  can be missed by B.
- **One device, six days.** Both filters must be re-checked on the multi-device data,
  with `device_id` added to every `GROUP BY` / `PARTITION BY` (noted in the SQL files).

## Output files (`results_v2/`)
`metrics_test.csv`, `metrics_cv_by_day.csv`, `cv_per_day.csv`, `feature_importance.csv`,
`predictions.csv`, `tree_rules_{A,B,C}.txt`, `decision_tree_{A,B,C}.png`,
`sql_filter_{A,B,C}.sql`, `run_summary.json`
