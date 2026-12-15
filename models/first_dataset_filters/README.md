# Attribute-based filter model

Owner: Ibrahim Alibayov (feature engineering, rule-based baseline)

> Newer model on ground truth v2 with context features (with and without sorting):
> see [README_context_v2.md](README_context_v2.md).

## What it does
Trains a shallow **Decision Tree** that predicts whether a record is `suspicious`
(ground truth v1) using **only attributes a database can read on unsorted data**.
The tree is converted into an SQL `WHERE` clause, which is the form of filter
Reach-U asked for.

It does **not** use distances, speeds, episodes or other columns created by the
labelling script, because the labels were calculated from them (leakage).

## How to run
From the repository root:

```bash
pip install -e ".[plots]" duckdb
python models/first_dataset_filters/train_attribute_filter.py
```

The script only reads `outputs/v1_original/trajectory_results_network_accuracy/labeled_trajectory.csv`
and writes new runs to `artifacts/reruns/first_dataset_filters/results/`, or to the path passed with `--output`. Existing output directories get a timestamped sibling. The committed `results/` directory remains the historical reference. It never changes the ground-truth files.

## Method
- **Split:** chronological 70/30, the same as the ground-truth script (test starts at step 11113).
- **Tuning:** tree depth (2-4) and decision threshold are chosen on the last 25% of the
  training period. The test period is never used for any choice.
- **Feature sets compared** (same tree, same tuning):
  - A: network attributes (`server`, `application_name`, `message_name`, `apn_name`,
    `device_interface_type`, `network`, `geometry_type`, `cell_updated_flag`; missing = own category)
  - B: A + per-second aggregates (rows, cells, networks in the same second; computable with
    `GROUP BY` second, no ordering)
  - C: B + geometry (`outer_radius`, sector width, rat/network mismatch)
- **Baselines:** remove nothing; the existing filter (`cell_updated_flag IS NULL AND apn_name <> 'ims'`);
  the best searched rule (`server = 'E-AMF1'`).
- **Metrics:** precision, recall, F1, rows removed, normal rows removed, and the share of
  1-second / 10-second windows that still have at least one record.

## Results (test period, 4,763 rows, 235 suspicious)

| Method | Rows removed | Precision | Recall | F1 | Seconds kept |
|---|---|---|---|---|---|
| Remove nothing | 0 | - | 0.00 | 0.00 | 100% |
| Existing filter | 2,927 (61.5%) | 0.06 | 0.76 | 0.11 | 87.7% |
| `server = 'E-AMF1'` | 87 (1.8%) | 1.00 | 0.37 | 0.54 | 94.7% |
| **Decision tree (set A, depth 2)** | 87 (1.8%) | 1.00 | 0.37 | 0.54 | 94.7% |

Learned filter (`results/sql_filter.sql`):

```sql
WHERE (server = 'E-AMF1' AND (application_name IS NULL OR application_name <> 'S1-AP'))
   OR (application_name = 'S1-AP' AND device_interface_type = 'N1')
```

Feature-set comparison (`results/feature_set_comparison.csv`): set A had the best
validation F1 and was chosen. Adding geometry (set C) made test F1 drop to 0.05, because
exact `outer_radius` values identify individual cells, so the tree memorises places
seen in training instead of learning general patterns.

## Interpretation and limitations
- The tree independently found the `server = 'E-AMF1'` rule and added a second one:
  `S1-AP` (a 4G signalling protocol) recorded on `N1` (a 5G interface). A possible reading
  is that records created during 4G/5G handovers carry a stale or wrong cell location.
  This is a hypothesis to confirm with Reach-U.
- In the training period the same filter is far less precise (147 of 321 removed rows
  suspicious, 46%), so the perfect test precision is likely specific to that period.
- One device, five days. The result must be re-checked on the multi-device data, with
  devices (not time) separating training and testing.
- Labels are rule output (ground truth v1), not verified locations. Labels near the split
  boundary use rows from the other side, so the test is not fully independent.

## Output files (`results/`)
`metrics_test.csv`, `feature_set_comparison.csv`, `feature_importance.csv`,
`tree_rules.txt`, `decision_tree.png`, `sql_filter.sql`, `run_summary.json`
