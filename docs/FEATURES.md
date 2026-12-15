# Features used by the fitted models

This page defines the features. For which of them matter, see the [feature experiments](../models/feature_engineering_v3/README.md).

Each trajectory is processed independently in file order. An episode is a consecutive run with unchanged `eci_nci`, `network`, latitude and longitude. Episode location is its first coordinate, radius its maximum nonnegative `outer_radius`, and times are the first and last timestamps. `log` below means `log1p`: natural logarithm of one plus the value. All records in an episode share its features. The maximum radius is used as supplied; it is not multiplied for 4G.

## KNN, rare cluster and tree ensembles

| Features | Meaning |
| --- | --- |
| `log_prev_center_m`, `log_next_center_m` | Log distance between cell centers and the preceding or following episode. |
| `log_prev_separation_m`, `log_next_separation_m` | Log minimum circular separation: max(0, center distance minus both radiuses). |
| `log_bridge_separation_m` | Log minimum circular separation of the previous and next episodes. |
| `overlap_prev`, `overlap_next` | Whether the uncertainty circles overlap the previous or next episode. |
| `support_before`, `support_after` | Proportion of up to four preceding or following episodes with overlapping circles, among those with usable separations. |
| `log_episode_size` | Log number of records in the episode. |
| `log_duration_s` | Log elapsed time between first and last episode timestamps, when nonnegative. |
| `duration_invalid` | Timestamp duration missing or negative. |
| `log_prev_gap_s`, `log_next_gap_s` | Log positive time gap to the preceding or following episode. |
| `prev_gap_nonpositive`, `next_gap_nonpositive` | Whether the preceding or following gap is zero or negative. |
| `log_prev_speed_kmh`, `log_next_speed_kmh` | Log speed implied by minimum separation and a positive time gap. |
| `log_radius_m` | Log episode outer radius. |

Missing values at trajectory edges and in input data are imputed from training data.

#### v3 first and v3, v5
KNN fits median imputation with missingness indicators and robust scaling on its training records. Rare cluster uses the same preprocessing on its training episodes. 

#### v4 (no KNN)
Rare cluster fits median imputation with missingness indicators and robust scaling on its training episodes. 

## Clean Isolation Forest

These are the eight features of the existing clean script. The model is fitted on episodes rather than individual rows. Missing values are median-imputed with indicators, using only training episodes.

| Features | Meaning |
| --- | --- |
| `prev_log_center_distance_m`, `next_log_center_distance_m` | Log center distance to previous or next episode. |
| `prev_log_gap_s`, `next_log_gap_s` | Log gap in seconds, clipped at zero before the logarithm. |
| `prev_nonpositive_gap`, `next_nonpositive_gap` | One for a zero or negative gap; missing gaps are zero in the existing definition. |
| `log_episode_rows` | Log number of records in the episode. |
| `log_episode_duration_s` | Log elapsed episode time, clipped at zero. |

Distances are haversine distances, not road distances. Radius circles are approximate; sector direction is not used. Time features are evidence, not proof that a jump is impossible. These offline features can use later observations; they are not a real-time prediction design.

## New v3 fields

#### v3 first

`indoor` and `celltype_name` are preserved in the source and row-level outputs, but they are not inputs to these five reproduced methods. The comparison is therefore a same-feature rerun, not a test of whether the new fields improve filtering. Their transition patterns would require a separately evaluated feature experiment.

#### v3 

KNN and rare cluster also use eight episode-level cell-context values: `start_indoor`, `start_nonmacro`, `indoor_change_in_episode`, `macro_change_in_episode`, `prev_indoor_change`, `next_indoor_change`, `prev_macro_change`, and `next_macro_change`. They encode indoor/outdoor and macro/non-macro categories, changes between the first and last record in an episode, and changes between adjacent episodes. Each has a separate `_unknown` indicator. Known values are 0 or 1; for an unknown value the corresponding value is 0 and its unknown indicator is 1. Thus 16 columns are added to the original 19, for 35 numeric features. `Data_track1` does not have these fields, so all eight values are unknown there. The clean Isolation Forest still uses its existing eight features. No network radius multiplier is applied.

#### v4

Rare cluster also uses eight episode-level cell-context values: `start_indoor`, `start_nonmacro`, `indoor_change_in_episode`, `macro_change_in_episode`, `prev_indoor_change`, `next_indoor_change`, `prev_macro_change`, and `next_macro_change`. They encode indoor/outdoor and macro/non-macro categories, changes between the first and last record in an episode, and changes between adjacent episodes. Each has a separate `_unknown` indicator. Known values are 0 or 1; for an unknown value the corresponding value is 0 and its unknown indicator is 1. Thus 16 columns are added to the original 19, for 35 numeric features. The clean Isolation Forest still uses its existing eight features. No network radius multiplier is applied.


#### v5

KNN, rare cluster and the tree ensembles also use eight episode-level cell-context values: `start_indoor`, `start_nonmacro`, `indoor_change_in_episode`, `macro_change_in_episode`, `prev_indoor_change`, `next_indoor_change`, `prev_macro_change`, and `next_macro_change`. They encode indoor/outdoor and macro/non-macro categories, changes between the first and last record in an episode, and changes between adjacent episodes. Each has a separate `_unknown` indicator. Known values are 0 or 1; for an unknown value the corresponding value is 0 and its unknown indicator is 1. Thus 16 columns are added to the original 19, for 35 numeric features. The clean Isolation Forest still uses its existing eight features. No network radius multiplier is applied.

Random forest and histogram gradient boosting use the same 35 episode/context inputs as KNN and rare cluster, with training-fold median imputation and missingness indicators; they do not use the clean Isolation Forest feature subset.

## Truth v3 36-feature supervised experiment

The 36th predictor, `is_first_record_of_episode`, is 1 only for the first record in a consecutive location episode and 0 for later records. It is derived from file order without using any label. The supervised models use all 36 columns; rare-cluster and clean Isolation Forest controls retain their original episode-level definitions. See the [model guide](models/MODEL_GUIDE.md).
