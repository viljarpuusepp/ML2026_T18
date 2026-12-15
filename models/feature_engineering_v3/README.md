# Feature engineering on the 23 devices

Ibrahim, 22 Nov 2026, updated 6 Dec 2026 and 15 Dec 2026.

**Question:** which features separate suspicious records from normal ones on devices the
model has never seen, and how simple can the filter be?

## Summary (15 Dec)

1. **The most useful information is whether two coverage circles overlap.** If the circles of
   two neighbouring records overlap, the phone may not have moved at all.
2. **18 of the 35 team features can be left out** with almost the same scores.
3. **Two simple filters clean the track and keep every 15-minute window.** "Away and back"
   lowers the number of impossible jumps from 3,901 to 102, and "majority" to 1,106.
4. **The majority filter does not need sorted records.** It is also available as a query:
   [`majority_filter.sql`](majority_filter.sql).
5. **The v3 labels were made with a similar rule.** Viljar confirmed on 14 Dec that he marked
   non-overlapping jumps above 1 km/s and then checked the results. Good scores on v3 for the
   circle features therefore show agreement with that rule, not that the locations are wrong.

## Filters and the 15-minute windows (15 Dec)

Teet's main criterion is that each 15-minute window still has data after filtering. F1 does not
measure this, so `filters.py` adds two measures that need no labels. An *impossible jump* is a
step between two neighbouring kept records that needs more than 1,000 km/h, even after allowing
for both circles. All filters run on the 449,045 records in the v3 files.

| Filter | Needs sorting | Records removed | 15-minute windows kept | Impossible jumps left | F1 on v3 | F1 without e_6621 |
|---|---|---:|---:|---:|---:|---:|
| No filter | | 0% | 100% | 3,901 | | |
| Reach-U current filter | no | 30.3% | 93.7% | 808 | 0.05 | 0.01 |
| Truth v1 rules | yes | 3.0% | 97.8% | 487 | 0.35 | 0.26 |
| No overlap with previous record | yes | 1.1% | 99.93% | 1,029 | 0.40 | 0.83 |
| Speed bound 300 km/h, 1.5x radii | yes | 0.5% | 99.99% | 2,449 | 0.20 | 0.55 |
| **Away and back, 15 minutes** | yes | 1.5% | **100%** | **102** | 0.19 | 0.30 |
| **Majority in the same minute** | **no** | 0.7% | **100%** | 1,106 | 0.16 | 0.36 |

- **Away and back:** if the device leaves an area and is back within 15 minutes, remove the
  records in between. The record that returns to the area is kept.
- **Majority:** remove a record if its circle overlaps fewer than half of the records that the
  device has in the same minute. Minutes with fewer than 3 records are left alone.

Why the overlap rule has the best F1 but leaves ten times more impossible jumps: it removes the
first record after *every* jump, so it also removes the correct record when the device comes
back, and it keeps the rest of a longer wrong stay. The v3 labels were made in the same way.

`majority_filter.sql` was run in SQLite on records in random order. It gives the same decision
as the Python version for all 449,045 records. It has not been run on PostgreSQL or on
Reach-U's database.

Limits:
- Both filters were chosen on these 23 devices. They need a check on new data.
- The jump count favours "away and back" a little, because that filter removes exactly the
  records between two matching areas.
- "Away and back" can remove a real trip that is shorter than 15 minutes. For 86% of the removed
  trips, at least one direction would need more than 1,000 km/h.
- Neither filter solves the long suspicious blocks in e_6621 (last table on this page).

Full tables: `results/filter_results.csv` and `results/filter_jumps_per_device.csv`.

## Which features matter (15 Dec)

The models use 35 features in nine groups. The table shows how many points of average precision
a model loses when one group is shuffled between stays, so a higher number means the group
matters more. It is on the 22 devices without e_6621. A stay is a run of records with the same
cell, network and location.

| Feature group | Features | v3, boosting | v3, random forest | v5, boosting | v5, random forest |
|---|---:|---:|---:|---:|---:|
| Circle gap and overlap | 4 | **38** | **49** | 0 | 0 |
| Length of stay | 3 | **47** | **37** | **23** | **24** |
| Implied speed across the gap | 2 | 22 | 19 | 0 | 0 |
| Support from nearby stops | 2 | 6 | 23 | 0 | 0 |
| Time gaps | 4 | 3 | 6 | 3 | 2 |
| Distance between cell centres | 2 | 2 | 13 | **30** | **30** |
| Cell radius | 1 | 0 | 1 | 0 | 0 |
| Return gap | 1 | 0 | 0 | 0 | 0 |
| Indoor and cell type | 16 | 0 | -3 | 0 | 0 |
| *Average precision before shuffling* | 35 | 76 | 68 | 96 | 95 |

- **The labels decide what the models learn.** Trained on v3, they use the circles. Trained on
  v5, they ignore the circles and use the distance between cell centres, which does not allow
  for the size of the cells. Most v5 labels come from the v4 pattern, and most of those records
  have overlapping circles (see the v4 section below).
- **Length of stay is partly a label effect.** v3 usually marks only the first record after a
  jump, so stays with a single record are the safest guess for the model.

Gradient boosting trained again with other feature sets:

| Feature set | Features | F1 on v3 | F1 on v3 without e_6621 | F1 on v5 |
|---|---:|---:|---:|---:|
| All team features | 35 | 0.33 | 0.56 | 0.88 |
| Without return gap, cell radius, indoor and cell type | 17 | 0.33 | 0.56 | 0.88 |
| Only circle gap, speed, support and length of stay | 11 | 0.33 | 0.57 | 0.74 |
| All, plus "first record of the stay" | 36 | 0.40 | 0.88 | 0.88 |

The last row is **not** a recommendation. The new feature raises F1 on v3 because it copies how
v3 was labelled, and it adds nothing on v5.

Full tables: `results/importance_*.csv` and `results/feature_sets_*.csv`.

## Test on the v3 hand labels (22 Nov)

### Main results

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
   sample does not hold on 23 devices (F1 0.07, removes 20% of records).
   *Correction, 15 Dec:* this is true for the small trees tested here, but not for every filter
   without sorting. The majority filter above removes 0.7% of records and most impossible jumps.
5. **My new excursion features did not help.** Adding them to the team's episode features
   did not improve held-out scores, so I do not recommend using them.

### Results on held-out devices

Truth v3, direct hand labels only: 362,608 records, 7,156 suspicious. Trained models use
5 folds that hold out whole devices, with thresholds chosen on training devices only.

| Method | Precision | Recall | F1 | F1 without e_6621 | Records removed |
|---|---:|---:|---:|---:|---:|
| Reach-U current filter | 0.03 | 0.42 | 0.05 | 0.01 | 29.5% |
| Truth v1 rules | 0.29 | 0.44 | 0.35 | 0.26 | 3.0% |
| **One-line rule: no overlap with previous record** | **0.76** | 0.27 | **0.40** | **0.83** | 0.7% |
| Small tree, depth 3 (sorted) | 0.82 | 0.27 | 0.40 | 0.87 | 0.6% |
| Small tree, own values only | 0.03 | 0.95 | 0.06 | 0.01 | 62.9% |
| Small tree, time windows (no sorting) | 0.04 | 0.41 | 0.07 | 0.05 | 20.4% |
| Old rule C from the first sample | 0.77 | 0.02 | 0.03 | 0.11 | 0.04% |
| Old rule B from the first sample | 0.27 | 0.01 | 0.03 | 0.09 | 0.1% |

For reference, Viljar's gradient boosting on Truth v3 has precision 0.46, recall 0.25 and
F1 0.33. It uses different folds, so the comparison is approximate.

The depth-3 tree relies almost entirely on the same signal as the one-line rule (96% of its
importance), so the rule is the better choice: same score, nothing to train.

### Why these numbers need care

- **The rule repeats how the labels were made** (confirmed on 14 Dec). Jumps between circles
  that do not overlap were marked when the labels were created, so high agreement is expected
  and does not prove that the locations are wrong.
- **The rule was chosen after looking at this data.** It needs a check on new data or on
  labels made independently.
- **Wide uncertainty.** The F1 range over resampled devices is 0.20–0.87, mostly depending on
  whether e_6621 is drawn.
- **It needs records sorted by time within each device.** It suits a batch run after late data
  has arrived, not a filter on each record alone.
- **False alarms:** it flags 611 records marked OK. Only 12% of them directly follow a
  labelled jump, so most are not simply the "return" record of an A-B-A.

### Correction to earlier numbers

The precision of **0.95** (recall 0.07) that I reported for rule C on 17 Nov was too high. That
score included 2,385 automatically inferred duplicate labels, which are all positive, and 526
of the rule's 640 hits fell in those rows. On direct hand labels, rule C has **precision 0.77
and recall 0.016**. Rule B drops from 0.62 / 0.05 to 0.27 / 0.014.

## Same rules on v4 and v5 labels (6 Dec)

`cross_reference.py` scores the circle-overlap rules against three label sets on the 23 devices
in `data/labels/Labeled v5`: v3 hand labels, Marielin's v4 pattern labels (the test-run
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
   (F1 0.40 to 0.35). The hand labels were made on the v3 rows, which fits with how they were
   made (see the summary).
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
- `filters.py`: compares the simple filters and checks the query against the Python version.
- `majority_filter.sql`: the majority filter as a query.
- `feature_importance.py`: feature importance and smaller feature sets for v3 or v5.
- `results/`: `metrics.csv`, `per_device.csv`, `thresholds.json`, `final_rules.txt`,
  `tree_importance.csv`, and from `cross_reference.py`: `cross_reference_metrics.csv`,
  `v4_split_by_overlap.csv`, `stricter_pattern_label.csv`. From `filters.py`:
  `filter_results.csv`, `filter_jumps_per_device.csv`. From `feature_importance.py`:
  `importance_v3.csv`, `importance_v5.csv`, `feature_sets_v3.csv`, `feature_sets_v5.csv`.

```powershell
python build_features.py <checkout_of_main> features.pkl
python evaluate.py features.pkl results
python cross_reference.py <checkout_of_main> results
python filters.py <checkout_of_main> results
python feature_importance.py <checkout_of_main> results v3
python feature_importance.py <checkout_of_main> results v5
```
