# Isolation Forest features

This document describes the added columns and model inputs in the ReachU Isolation Forest scripts. The scripts engineer features from the uploaded trajectory; they do **not** use reference anomaly labels to fit the model.

There are two versions:

1. **Radius-aware:** `create_isolation_forest_retained.py` and the Isolation Forest part of `trajectory_unsupervised_experiment.py`. The copy in `ML2026_T18/Unsupervised models/` has the same executable code as the root `create_isolation_forest_retained.py` at the time of this document.
2. **Clean:** `clean_isolation_forest.py`. It uses center-to-center distances and does not use cell radius as a model feature.

The `feature_` prefix is added when features are written to output. The prefix does not mean that a feature is a ground-truth label or a model prediction.

## Common preparation

The input must already be in the intended trajectory order; neither script establishes the true arrival order. An **episode** is a consecutive run with the same `eci_nci`, `network`, `latitude`, and `longitude`. If any changes, a new episode starts. Each episode is one training/scoring observation, so repeated messages in a single run are not counted as separate model samples. Episode size remains a feature, however, so long runs can influence predictions.

The scripts parse `timestamp`; invalid timestamps become missing. For each episode they record its first and last time, first coordinates, and number of records. These episode-level features repeat on every output row belonging to the episode. Times may be wrong or delayed, so duration, gaps, and implied speeds can also be misleading.

In the formulas below, `log1p(x)` means the natural logarithm `ln(1 + x)`; it reduces the numerical range of large values. Distances are in meters, gaps and durations in seconds, and speeds in km/h **before** the logarithm. `prev` and `next` refer to the previous and following episodes in file order. The next-episode features make this an **offline** method and can bring information across the training/holdout boundary.

## Radius-aware version: 12 model features

This version assumes the uncertainty radius is `outer_radius ? 2` for `network = 4G` and `outer_radius ? 1` for all other network values. An episode uses the maximum effective radius among its records. This multiplier is an uncalibrated assumption; the original radius might already reflect cell-specific uncertainty. Areas are treated as circles even for sector-shaped cells.

For two episodes, `minimum separation = max(0, great-circle distance between centers ? radius 1 ? radius 2)`. A separation of zero means the circular approximations overlap or touch; it does not establish that the device stayed in the overlap.

| Added feature column | Calculation and interpretation |
|---|---|
| `feature_prev_log_separation` | `log1p(minimum separation)` between the current and previous episode. Larger values mean their circular areas are farther apart. |
| `feature_next_log_separation` | The same calculation for the current and next episode. |
| `feature_prev_log_time_gap` | `log1p(max(0, current first time ? previous last time))`. A negative gap becomes zero for this feature; a missing gap stays missing. |
| `feature_next_log_time_gap` | `log1p(max(0, next first time ? current last time))`. |
| `feature_prev_log_min_speed` | For a **positive** previous gap, `log1p(min(separation / gap ? 3.6, 1,000,000))`. This is a lower-bound speed under the circular approximation, not the observed device speed. Missing or nonpositive gaps give a missing value. |
| `feature_next_log_min_speed` | The equivalent lower-bound speed toward the next episode. |
| `feature_prev_nonpositive_time` | `1` if the previous gap is zero or negative, otherwise `0`. A missing gap also gives `0`; it is handled separately by imputation where applicable. |
| `feature_next_nonpositive_time` | `1` if the next gap is zero or negative, otherwise `0`, including when missing. |
| `feature_neighbor_bridge_log_separation` | `log1p(minimum separation)` between the **previous and next** episode areas, without using the current area. It helps describe whether the surrounding locations are near each other. |
| `feature_log_radius` | `log1p(max(0, episode effective radius))`, in meters before transformation. |
| `feature_log_episode_rows` | `log1p(number of records in the episode)`. |
| `feature_log_episode_duration` | `log1p(max(0, episode last time ? first time))`. Negative durations are clipped to zero. |

Example: if two episode centers are 5,000 m apart with effective radii 1,000 m and 2,000 m, their minimum separation is 2,000 m. With a positive 120-second gap, the lower-bound speed is `2,000 / 120 ? 3.6 = 60 km/h`. The corresponding model inputs are `ln(1 + 2,000)` and `ln(1 + 60)`.

## Clean version: 8 model features

The clean version does not use `outer_radius`, a 4G multiplier, minimum separation, or minimum speed as model inputs. Its center-to-center distances can therefore look large even when the cells' uncertainty areas overlap.

| Added feature column | Calculation and interpretation |
|---|---|
| `feature_prev_log_center_distance_m` | `log1p(great-circle distance in meters)` between current and previous episode centers. |
| `feature_next_log_center_distance_m` | The same center distance to the next episode. |
| `feature_prev_log_gap_s` | `log1p(max(0, current first time ? previous last time))`, with missing gaps left missing. |
| `feature_next_log_gap_s` | `log1p(max(0, next first time ? current last time))`, with missing gaps left missing. |
| `feature_prev_nonpositive_gap` | `1` for a zero or negative previous gap; `0` otherwise, including a missing gap. |
| `feature_next_nonpositive_gap` | `1` for a zero or negative next gap; `0` otherwise, including a missing gap. |
| `feature_log_episode_rows` | `log1p(number of records in the episode)`. |
| `feature_log_episode_duration_s` | `log1p(max(0, last time ? first time))`, in seconds before transformation. |

The clean model still uses `eci_nci`, network and coordinates to define episode boundaries. Those fields are not themselves separate model features in this version.

## Other columns added to output

| Column | Meaning |
|---|---|
| `episode_id` | Sequential identifier of the consecutive episode. It is a grouping key, not a model input. |
| `radius_effective_m` | **Radius-aware version only:** row's `outer_radius` multiplied by 2 for 4G, otherwise by 1. The model uses the maximum within the episode. |
| `first_step`, `last_step`, `records` | **Radius-aware version:** first and last original step and record count for the episode. These are output episode summaries; `log_episode_rows` is the corresponding model feature. |
| `size` | **Clean version:** number of records in the episode. `feature_log_episode_rows` is the transformed model feature. |
| `isolation_forest_score` | The negative of scikit-learn's `score_samples`; larger means more unusual. It is not a probability that a record is wrong. |
| `isolation_forest_threshold` | Cutoff derived from training episode scores. The radius-aware version uses the 95th percentile; the clean version uses `1 ? flag_fraction` (default 95th percentile). |
| `isolation_forest_flagged` | `True` if the episode score is at or above the cutoff. All rows of an episode receive the same flag. The retained-only CSV excludes flagged rows. |
| `partition` | `training` for the first 70% of rows in file order, adjusted to keep each episode together, or `holdout` for the remainder. |
| `prev_isolation_retained_step` | Step of the previous retained record; blank for the first retained record. |
| `prev_isolation_retained_latitude` | Latitude of the previous retained record, for mapping. |
| `prev_isolation_retained_longitude` | Longitude of the previous retained record, for mapping. |
| `prev_isolation_retained_timestamp` | Original timestamp of the previous retained record. |

`trajectory_unsupervised_experiment.py` additionally writes the LOF scores and flags, and merges `reference_suspicious` **after** fitting for evaluation. The standalone radius-aware script writes retained rows only. The clean script writes both labeled and retained CSVs. Parsed temporary timestamp columns and internal episode latitude/longitude are not added to the outputs.

## Missing values and model behavior

Before fitting, `SimpleImputer` learns medians from training episodes and fills missing feature values; `add_indicator=True` adds model-internal missingness indicators for columns with missing values during fitting. The exported `feature_...` columns are the values **before imputation**; the internal indicator columns are not written to the CSV. Exact behavior for an entirely missing feature depends on the installed scikit-learn version.

Both scripts fit 200 Isolation Forest trees with `random_state=42`. They score the training and holdout episodes using the fitted pipeline and reverse the sign of `score_samples`. The threshold is based on training-episode scores, not independently verified errors. A 5% episode cutoff does **not** imply 5% of records will be removed: episodes can have very different numbers of records, and the holdout's flagged proportion can differ.

A high score means unusual according to the selected features and training data. It is not proof of an error. A wrong timestamp, a valid isolated location, overlapping cell areas, or a long episode can influence it. Evaluation against the project's rule-generated reference measures agreement with that reference, not verified physical accuracy.
