# Rare-cluster feature dictionary

This document describes the features and output fields produced by `cluster_rare_trajectory.py`. The model operates on location episodes and then assigns an episode's results to every record in that episode. The 19 feature columns in `cluster_labeled.csv` and `cluster_retained.csv` contain the calculated values **before** model imputation and scaling; blank values mean the feature could not be calculated, not necessarily zero.

## Episode and distance definitions

An episode is a consecutive run in file order where `eci_nci`, `network`, `latitude`, and `longitude` do not change. The episode radius is the maximum supplied `outer_radius` in that run. The script moves its approximately 70/30 training/holdout split to an episode boundary, builds features separately in each block, and uses earlier and later episodes in the same block. The method is offline and file order is not a verified arrival clock.

Distances between coordinates use the Haversine great-circle calculation. The minimum separation between two episodes A and B is `max(0, center_distance_m - radius_A_m - radius_B_m)`. This approximates all coverage shapes as circles and uses the provided radii directly, without multiplying the 4G radius. Overlap or contact means the minimum separation is zero; it does not prove the device was inside either area.

`log1p(x)` below means the natural logarithm of `1 + x`. To convert a logged value back to its original units, use `expm1(value)`. Timestamp features use the supplied timestamps, which may be delayed, inaccurate, or out of order.

## Model input features

| Output column | Calculation and interpretation |
|---|---|
| `log_prev_center_m` | `log1p` of the great-circle center distance in meters from this episode to the immediately previous episode. Missing at the start of a partition. |
| `log_next_center_m` | `log1p` of center distance in meters to the immediately next episode. Missing at the end of a partition. |
| `log_prev_separation_m` | `log1p` of minimum separation in meters between this episode's and the previous episode's circular areas. |
| `log_next_separation_m` | `log1p` of minimum separation in meters between this episode's and the next episode's circular areas. |
| `log_bridge_separation_m` | `log1p` of minimum separation in meters between the previous and next episodes' circular areas. A small value alongside large separations to the current episode can describe a return pattern. |
| `overlap_prev` | `1.0` if the current and previous episode areas overlap or touch; `0.0` if separated; blank if unavailable. |
| `overlap_next` | The same overlap indicator for the current and next episode. |
| `support_before` | Fraction of up to four available preceding episode areas that overlap or touch the current episode area. From 0 to 1; blank if no comparison is available. |
| `support_after` | Corresponding fraction among up to four following episodes. |
| `log_episode_size` | `log1p` of the number of records in the current consecutive episode. Repeated records are not necessarily independent measurements. |
| `log_duration_s` | `log1p` of the nonnegative difference in seconds between the episode's last and first valid timestamps in file order. Blank if missing or negative. |
| `duration_invalid` | `1` when episode duration is missing or negative; otherwise `0`. This does not detect every inaccurate timestamp. |
| `log_prev_gap_s` | `log1p` of the positive gap in seconds from the previous episode's last valid timestamp to this episode's first valid timestamp. Blank if missing, zero, or negative. |
| `log_next_gap_s` | `log1p` of the positive gap in seconds from this episode's last valid timestamp to the next episode's first valid timestamp. Blank if missing, zero, or negative. |
| `prev_gap_nonpositive` | `1.0` if the available preceding-episode gap is zero or negative, `0.0` if positive, blank if unavailable. |
| `next_gap_nonpositive` | Equivalent indicator for the gap to the next episode. |
| `log_prev_speed_kmh` | `log1p` of preceding minimum separation divided by the positive preceding gap, multiplied by 3.6 to give km/h. Blank when unavailable or the gap is nonpositive. It is a lower-bound implied speed based on approximate coverage areas and timestamps, not a measured speed. |
| `log_next_speed_kmh` | Equivalent `log1p` lower-bound implied speed to the next episode. |
| `log_radius_m` | `log1p` of the episode's maximum supplied outer radius in meters. |

## Preprocessing and clustering

The script fits median imputation on training episodes and adds missing-value indicator features for input columns with missing values in training. It then fits `RobustScaler` on the imputed training features. The holdout block uses the fitted transformations; no labels are used. The indicator columns and scaled values are internal model inputs and are not individually exported.

K-means fits eight centers (`n_init=10`, `random_state=42`) with each episode weighted equally. A cluster is rare if it contains at most 5% of training episodes. The rule applies that cluster designation to both training and holdout episodes. The fitted model is not saved; each script run fits a new model and cluster numbers can differ between runs or inputs.

## Other added output columns

| Column | Meaning |
|---|---|
| `episode_id` | Sequential episode identifier **within the partition**; it restarts in the holdout. Use `partition` and `episode_id` together to identify an episode. |
| `partition` | `training` for the first block or `holdout` for the later block. |
| `cluster_id` | Number of the nearest K-means cluster in transformed feature space. Cluster numbers are arbitrary and not a severity ranking. |
| `centroid_distance` | Distance from the transformed episode features to their assigned cluster center. This is a model-space distance, not kilometers or meters. It is exported for inspection and is not used by the rare-cluster decision. |
| `cluster_suspicious` | `True` when the episode belongs to a cluster with no more than 5% of training episodes; otherwise `False`. This is a rare-pattern decision, not proof of a wrong location. |
| `prev_cluster_retained_step` | In the retained CSV, `step` of the previous retained row in file order. Blank for the first retained row. |
| `prev_cluster_retained_timestamp` | Timestamp of the previous retained row. |
| `prev_cluster_retained_latitude` | Latitude of the previous retained row. |
| `prev_cluster_retained_longitude` | Longitude of the previous retained row. |

Original input columns are kept. Original `prev_latitude` and `prev_longitude` refer to the source data's previous row, whereas the `prev_cluster_retained_*` fields are recalculated after removing flagged rows. A map line between retained rows can bridge removed observations and is not a verified route.

## Files

- `cluster_labeled.csv`: all input records and the calculated features and decisions.
- `cluster_retained.csv`: rows with `cluster_suspicious = False`, plus recalculated predecessor fields.
- `model_summary.json`: run counts, cluster counts, rare cluster IDs, settings and the model feature list.
- [Rare-cluster results](../../reports/RARE_CLUSTER_RESULTS_REPORT.md): comparison against the Ground Truth v2 snapshot used for that report.
