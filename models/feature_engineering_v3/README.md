# Feature engineering on the 23 devices (Truth v3)

Ibrahim, 22 Nov 2026, updated 6 Dec 2026 (section "Same rules on v4 and v5 labels").

**Question:** which features separate suspicious records from normal ones on devices the
model has never seen, and how simple can the filter be?

## Main results

1. **A one-line rule matches the hand labels on 22 of the 23 devices.** Flag a record when
   its coverage circle does not overlap the previous record's circle:

   `distance(this, previous) > radius(this) + radius(previous)`

   Outside e_6621 it finds 98.2% of the suspicious records and flags only 0.18% of the
   records marked OK.
2. **Device e_6621 is a separate problem.** It holds 77% of the hand-labelled suspicious
   records, and every method finds only about 5–7% of them. Six long blocks make up 4,612 of
   its 5,628 suspicious records (table below). Most of those records have no jump next to
   them, so jump features cannot see them.
3. **A record's own values do not work.** A filter on attributes alone gets F1 0.06 and
   removes 63% of the records. This answers the question in Teet's task sheet, at least for
   these labels.
4. **Filters without sorting do not transfer.** The "group by second" result from the first
   sample does not hold on 23 devices (F1 0.07, removes 20% of records). Our earlier finding
   that sorting is not needed should be dropped.
5. **My new excursion features did not help.** Adding them to the team's episode features
   did not improve held-out scores, so I do not recommend using them.

## Results on held-out devices

Truth v3, direct hand labels only: 362,608 records, 7,156 suspicious. Trained models use
5 folds that hold out whole devices, with thresholds chosen on training devices only.

| Method | Precision | Recall | F1 | F1 without e_6621 | Records removed |
|---|---:|---:|---:|---:|---:|
| Reach-U current filter | 0.03 | 0.42 | 0.05 | 0.01 | 29.5% |
| Truth v1 rules | 0.29 | 0.44 | 0.35 | 0.26 | 3.0% |
| **One-line rule: no overlap with previous record** | **0.76** | 0.27 | **0.40** | **0.84** | 0.7% |
| Small tree, depth 3 (sorted) | 0.82 | 0.27 | 0.40 | 0.87 | 0.6% |
| Small tree, own values only | 0.03 | 0.95 | 0.06 | 0.01 | 62.9% |
| Small tree, time windows (no sorting) | 0.04 | 0.41 | 0.07 | 0.05 | 20.4% |
| Old rule C from the first sample | 0.77 | 0.02 | 0.03 | 0.11 | 0.04% |
| Old rule B from the first sample | 0.27 | 0.01 | 0.03 | 0.09 | 0.1% |

For reference, Viljar's gradient boosting on Truth v3 has precision 0.46, recall 0.25 and
F1 0.33. It uses different folds, so the comparison is approximate.

The depth-3 tree relies almost entirely on the same signal as the one-line rule (96% of its
importance), so the rule is the better choice: same score, nothing to train.

## Why these numbers need care

- **The rule may be repeating how the labels were made.** If jumps were marked by looking at
  circles that do not overlap, high agreement is expected and does not prove the locations
  are wrong. Viljar can confirm how the labelling worked.
- **The rule was chosen after looking at this data.** It needs a check on new data or on
  labels made independently.
- **Wide uncertainty.** The F1 range over resampled devices is 0.20–0.87, mostly depending on
  whether e_6621 is drawn.
- **It needs records sorted by time within each device.** It suits a batch run after late data
  has arrived, not a filter on each record alone.
- **False alarms:** it flags 611 records marked OK. Only 12% of them directly follow a
  labelled jump, so most are not simply the "return" record of an A-B-A.

## Correction to earlier numbers

The precision of **0.95** (recall 0.07) that I reported for rule C on 17 Nov was too high. That
score included 2,385 automatically inferred duplicate labels, which are all positive, and 526
of the rule's 640 hits fell in those rows. On direct hand labels, rule C has **precision 0.77
and recall 0.016**. Rule B drops from 0.62 / 0.05 to 0.27 / 0.014.

## Same rules on v4 and v5 labels (6 Dec)

`cross_reference.py` scores the circle-overlap rules against three label sets on the 23 devices
in `data/Gound truth/Labeled v5`: v3 hand labels, Marielin's v4 pattern labels (the test-run
version already in the v5 files), and v5 (v3 or v4). Nothing is trained. ROC AUC and average
precision use the separation in metres as the score.

**The rule reproduces the 22 Nov result exactly** on v3 rows (TP 1,933, FP 611, FN 5,223).

| Reference | Rule | Precision | Recall | F1 | ROC AUC | Avg. precision | Flagged |
|---|---|---:|---:|---:|---:|---:|---:|
| v3 hand | no overlap with previous | 0.76 | 0.27 | 0.40 | 0.63 | 0.22 | 0.7% |
| v4 pattern | no overlap with previous | 0.89 | 0.05 | 0.09 | 0.52 | 0.38 | 1.8% |
| v4 pattern | no overlap with previous or next | 0.87 | 0.07 | 0.13 | 0.53 | 0.39 | 2.9% |
| v5 | no overlap with previous | 0.93 | 0.05 | 0.09 | 0.52 | 0.39 | 1.8% |
| v5 | no overlap with previous or next | 0.90 | 0.07 | 0.13 | 0.53 | 0.40 | 2.9% |

v3 hand uses neighbours among v3 rows (as before). v4 and v5 use neighbours among all
535,572 records. Full table: `results/cross_reference_metrics.csv`.

Main points:

1. **93% of v4 pattern flags have circles that overlap both neighbours** (176,082 of 189,602).
   This matches Viljar's review of the v4 script (most A-B-A patterns overlap the A circle).
2. **Those overlapping v4 flags almost never match the hand labels.** Where the hand labels
   exist, 0.9% of them are suspicious, which is lower than the 1.8% among records v4 does not
   flag. v4 flags whose circles are separate from a neighbour: 30.4% suspicious.
   (`results/v4_split_by_overlap.csv`)
3. **A stricter pattern label: "v4 pattern and no overlap with previous or next".** It flags
   2.5% of records instead of 35.4%. Against the hand labels, precision goes from 0.02 to
   0.30, recall from 0.42 to 0.25, F1 from 0.04 to 0.28. This is almost the same as the
   overlap rule alone (F1 0.28), so v4 adds little on top of the radius check.
   (`results/stricter_pattern_label.csv`)
4. **The rule's agreement with the hand labels depends on which records are neighbours.**
   With neighbours from all records instead of v3 rows, precision falls from 0.76 to 0.52
   (F1 0.40 to 0.35). The hand labels were made on the v3 rows, so this is another sign the
   rule may repeat how the labels were made.
5. **As a ranking score, separation is weak** (ROC AUC 0.52 to 0.63), because most suspicious
   records have zero separation. The rule finds jumps, not records inside a long wrong block.

Caveats: the rule was chosen on the v3 hand labels, so v3 rows are not an independent test.
None of the three label sets is physical truth, and v4 is a test run that Marielin is
replacing.

## Long suspicious blocks in e_6621 to review

| First step | Last step | Records | Start (UTC) | End (UTC) | Cells | Locations |
|---:|---:|---:|---|---|---:|---:|
| 22530 | 24877 | 1,681 | 23 Oct 00:10 | 23 Oct 17:28 | 2 | 2 |
| 1898 | 3374 | 1,287 | 19 Oct 03:43 | 19 Oct 15:05 | 22 | 8 |
| 1 | 1431 | 1,259 | 19 Oct 00:01 | 19 Oct 02:48 | 9 | 3 |
| 1671 | 1832 | 146 | 19 Oct 03:22 | 19 Oct 03:40 | 7 | 3 |
| 3376 | 3536 | 129 | 19 Oct 15:05 | 19 Oct 15:20 | 15 | 9 |
| 5230 | 5341 | 110 | 19 Oct 18:19 | 19 Oct 18:34 | 23 | 9 |

## Setup notes

- **Excluded from the models:** `tac` and `device` (nearly one value per device, so useless on
  unseen devices), and raw per-day cell counts. In the first run a tree used those counts to
  memorise e_6621's blocks, which caused false alarms on other devices.
- **Training weights:** each device counts equally, so e_6621 cannot dominate the tree.
- **Not used in `evaluate.py`:** Marielin's v4 labels, because she said they were a test run and an improved
  version is coming. On the hand-reviewed records, v4 flags 37.0% of those marked OK and 53.8%
  of those marked suspicious, so v4 and the hand labels describe quite different things.

## Files and how to run

- `build_features.py`: builds the features. Feature groups: `a_` own values, `b_` time windows
  (no sorting), `c_` previous records, `d_` new excursion features, `e_` team features.
- `evaluate.py`: runs the held-out test and writes `results/`.
- `cross_reference.py`: scores the overlap rules against v3 hand, v4 pattern and v5 labels.
- `results/`: `metrics.csv`, `per_device.csv`, `thresholds.json`, `final_rules.txt`,
  `tree_importance.csv`, and from `cross_reference.py`: `cross_reference_metrics.csv`,
  `v4_split_by_overlap.csv`, `stricter_pattern_label.csv`.

```powershell
python build_features.py <checkout_of_main> features.pkl
python evaluate.py features.pkl results
python cross_reference.py <checkout_of_main> results
```
