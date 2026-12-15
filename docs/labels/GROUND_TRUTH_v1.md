**DISCLAIMER: this document was modified using AI**

# Reach-U trajectory ground truth: version 1

**Status:** The project owner designated the labels in this version as the ground-truth reference on 2 November 2026. They are the agreed reference for project comparisons, not independently verified physical locations.

## Authoritative data

- Label file: [archived labeled trajectory](<../../outputs/v1_original/trajectory_results_network_accuracy/labeled_trajectory.csv>)
- Historical SHA-256 with CRLF line endings: `6115028A7920C62EEC74C685F0A34E4D47BA9A6FAE1791F92964500A0B8415A6`
- SHA-256 of the repository copy with LF line endings: `BA1AB310549C6263AC3DCFC2C07DD8143425C6DFB1431379E82084A9C5BF0BDC`
- The repository copy matches the historical checksum when its line endings are converted to CRLF.
- Source data: [data_mod.csv](<../../data/labels/data_mod.csv>).
- Each input record is identified by `step`, which must be unique. The reference includes all 15,875 source records in their original sequence.
- `suspicious = true` means the ground-truth label is suspicious: 889 records. `suspicious = false` means the ground-truth label is not suspicious: 14,986 records.
- `reason` records the rule applied when generating the label; `confidence` is a qualitative rule annotation, not a calibrated probability.
- The historical file and its CRLF checksum define version 1. The committed replay under `outputs/v1_replay/` explicitly used multiplier 2 and matches all 15,875 original labels. The current default (multiplier 1) flags 904 records rather than 889; 15 labels differ. New runs use `artifacts/reruns/v1/` (or an explicit output directory), with a timestamped sibling if the destination already exists. A changed label, regenerated file, or changed source requires a separately identified version and a record of the change; do not silently replace version 1.

## How the labels were established

The project owner accepted the output of the offline, 4G-aware trajectory filter as the reference. The script is [`src/labeling/trajectory_results_network_accuracy_build.py`](../../src/labeling/trajectory_results_network_accuracy_build.py). The input is retained unchanged. The filter uses the entire sequence, including later observations, so it is not a real-time labeling method.

The filter groups consecutive observations with the same cell, coordinates, and network into episodes. It compares circular uncertainty areas using great-circle center distances and minimum separation `max(0, center distance - effective radius 1 - effective radius 2)`. For 4G it uses twice the supplied outer radius; for 5G it uses the supplied radius. The multiplier is a provisional assumption, not a calibrated measurement, and `network` controls it where network and `rat_id` disagree.

The filter uses episode context, return patterns, spatial separations and time gaps. Its exploratory thresholds include 500 m for separated return areas, 10 km for a large separation, 250 km/h for plausible lower-bound speed, and a 60-second window for the supported A → B → A → B transition. Steps 1814 and 1870 are retained through this general transition rule; steps 1813 and 1869 are flagged. No manual step-specific override is applied in version 1. The companion README and build script provide the complete logic.

## Use and limitations

Use the `suspicious` column of the authoritative file as the agreed target when comparing filtering approaches. Join predictions to labels by `step`, check one-to-one coverage, and report both suspicious records removed and non-suspicious records removed. Treat performance as agreement with this reference. The labels were generated from the same observations and are not an independent audit; circular evaluation and leakage are possible, especially when using features or context from the labeling algorithm. Split evaluation by time or journey and prevent data from the evaluation period entering model training or feature calculation when assessing deployment performance.

Timestamps may be incorrect or delayed, and there is no independent arrival time. A retained point is not proof of a correct location. The 4G multiplier and speed thresholds are assumptions. Repeated network messages may not be independent measurements. The reference does not establish a verified real-world trajectory or guarantee that one correct observation remains in every 10-second interval.

The companion `retained_trajectory.csv` contains only the 14,986 rows labeled not suspicious. For plotting filtered rows use `prev_retained_latitude` and `prev_retained_longitude`, recalculated after filtering. A line can bridge a gap created by removal. The coverage file reports 3,526 observed 10-second bins, of which 250 have no retained record; empty periods with no input record are excluded and timestamps are not independently verified.

The earlier time-aware, pattern-aware, and manual-correction folders are not this reference version. The separately prepared `review_sample.csv` has not been independently reviewed. Record any later human corrections and their basis, then issue a new reference version rather than overwriting this one.

## Column dictionary

This dictionary covers all columns in the authoritative `labeled_trajectory.csv`. Original-field definitions distinguish the source workbook's definitions from interpretations; derived-field definitions follow the version 1 build script. Booleans are `True` or `False`. A blank normally means unavailable or not applicable; do not treat it automatically as zero or `False`.

### Original data columns

| Column | Meaning and example |
|---|---|
| `Unnamed: 0` | Input CSV's zero-based index, e.g. `0`; use `step` as the record identifier. |
| `step` | Source-defined row sequence number, e.g. `1814`. It is not a verified arrival order. |
| `rat_id` | Radio access technology code, interpreted from its name and values; `23` usually accompanies 5G and `6` 4G. No authoritative code dictionary was provided. |
| `eci_nci` | Source-defined cell identifier: ECI for 4G or NCI for 5G standalone. Example: `16384966659`. |
| `network` | Recorded network generation, `4G` or `5G`. The filter uses this field to select the uncertainty multiplier. |
| `timestamp` | Original event timestamp, e.g. `2025-12-24 17:51:26.216588`. The source workbook used UTC `Z`; the CSV has no timezone suffix. Timestamps may be wrong or delayed. |
| `latitude` | Decimal-degree latitude of the cell location reference point, e.g. `49.0741`; not necessarily the device's exact location. |
| `longitude` | Decimal-degree longitude of that reference point, e.g. approximately `15.2558`. |
| `geometry_type` | Source-defined geometry type, `ARC` or `CIRCLE`. The ground-truth filter approximates both by circles. |
| `start_angle` | Interpreted start of sector angle in degrees, e.g. `140`; angle reference and direction are not documented. |
| `end_angle` | Interpreted end of sector angle in degrees, e.g. `260`. An interval may cross zero. |
| `outer_radius` | Source-defined outer radius / location accuracy, in meters, e.g. `5984`. |
| `inner_radius` | Interpreted inner radius in meters; all populated source values are `0`. |
| `cell_updated_flag` | An observed `0`, `1`, or blank flag apparently related to cell updates. Exact semantics and blank meaning are not documented. |
| `device_interface_type` | Network interface label, such as `N1`, `N11`, or `S1_MME`; the source does not define each code. |
| `server` | Network server or node label, e.g. `F-AMF2`; its exact reporting role is not documented. |
| `application_name` | Network protocol, application, or functional category label, e.g. `NG-AP` or `NSMF`. |
| `message_name` | Network message or procedure label, e.g. `NGAPINIT_CTX_SETUP`; it does not by itself prove physical movement. |
| `apn_name` | Access-point or service name, e.g. `ims` or `pda`, where present; blanks are not defined as any particular value. |
| `timestamp_mod` | Source-derived timestamp truncated to the whole second in this file; it is not independent timing evidence. |
| `prev_latitude` | Latitude from the preceding **original** input row; blank on the first row. It is not recalculated when records are filtered. |
| `prev_longitude` | Longitude from the preceding **original** input row; blank on the first row. |

### Time and data-quality features

| Column | Meaning |
|---|---|
| `time_invalid` | Original timestamp cannot be parsed. |
| `time_gap_prev_s` | Current timestamp minus preceding input row's timestamp, in seconds; can be zero or negative. |
| `time_gap_next_s` | Next input row's timestamp minus current timestamp, in seconds; can be zero or negative. |
| `time_order_issue` | Timestamp is invalid, or either adjacent row time gap is negative. |
| `time_long_gap` | Either adjacent row time gap exceeds 3,600 seconds. |
| `rat_network_mismatch` | Pair is not one of the observed common pairs `23`/`5G` or `6`/`4G`; a pattern flag, not a confirmed error. |
| `cell_updated_flag_missing` | `True` when `cell_updated_flag` is blank. |
| `apn_name_missing` | `True` when `apn_name` is blank. |
| `device_interface_type_missing` | `True` when `device_interface_type` is blank. |
| `server_missing` | `True` when `server` is blank. |
| `application_name_missing` | `True` when `application_name` is blank. |
| `message_name_missing` | `True` when `message_name` is blank. |
| `time_spatial_disagreement` | A neighboring episode's minimum implied speed exceeds 250 km/h, while neither `isolated_return` nor `return_bridge_4` is true. It is a proxy, not proof of an incorrect timestamp. |
| `time_speed_undefined` | A neighboring episode gap is zero or negative. Missing gaps at boundaries are not included by this flag. |
| `time_unreliable_proxy` | `time_order_issue`, `time_spatial_disagreement`, or `time_speed_undefined` is true. It cannot detect all wrong timestamps. |

### Spatial and episode features

An episode is a consecutive run with the same `eci_nci`, latitude, longitude, and `network`. Episode-level features repeat on each row of the episode. Distances use circular approximations, not the actual sector geometry. The effective radius for an episode is the maximum effective radius among its rows.

| Column | Meaning |
|---|---|
| `uncertainty_radius_multiplier` | `2.0` for `network = 4G`; `1.0` for all other values. This is an uncalibrated assumption. |
| `effective_outer_radius_m` | `outer_radius × uncertainty_radius_multiplier`, in meters. The original radius is unchanged. |
| `episode_id` | Sequential identifier of the consecutive location episode. |
| `episode_size` | Number of rows in the episode. |
| `episode_duration_s` | Last minus first timestamp within the episode, in seconds. |
| `prev_center_distance_m` | Great-circle distance in meters between this episode's center and the preceding episode's center. |
| `next_center_distance_m` | Great-circle distance in meters between this episode's center and the next episode's center. |
| `prev_min_separation_m` | `max(0, prev_center_distance_m − current effective episode radius − previous effective episode radius)`, in meters. |
| `next_min_separation_m` | The same minimum-separation calculation against the next episode, in meters. |
| `prev_area_overlap` | Whether current and previous circular bounds overlap or touch (`prev_min_separation_m = 0`); blank at the start. |
| `next_area_overlap` | Whether current and next circular bounds overlap or touch; blank at the end. |
| `prev_episode_gap_s` | Current episode's first timestamp minus previous episode's last timestamp, in seconds. |
| `next_episode_gap_s` | Next episode's first timestamp minus current episode's last timestamp, in seconds. |
| `prev_min_speed_kmh` | Previous minimum separation divided by a positive previous episode gap, converted to km/h; blank for nonpositive or missing gaps. |
| `next_min_speed_kmh` | Next minimum separation divided by a positive next episode gap, converted to km/h; blank for nonpositive or missing gaps. |
| `support_before_4` | Number of up to four preceding episodes whose circular bounds overlap the current episode. |
| `support_after_4` | Number of up to four following episodes whose circular bounds overlap the current episode. |
| `return_bridge_4` | At least one of the previous four episodes overlaps at least one of the next four episodes; this does not require either to overlap the current episode. |
| `isolated_return` | Immediate previous and next episode areas overlap each other, while each has more than 500 m minimum separation from the current episode. |
| `repeated_excursion` | An isolated or supported return excursion whose current episode contains more than one row. |
| `large_spatial_discontinuity` | Minimum separation from either immediate neighboring episode is over 10 km; this feature alone does not always make a record suspicious. |
| `supported_transition` | Episode is one of the two B episodes in a qualifying A → B → A → B pattern: matching A and B circular areas, over 500 m between A and B, first B time-plausible at no more than 250 km/h, B starts within 60 seconds, and final B has at least two records. |

### Ground-truth and plotting columns

| Column | Meaning |
|---|---|
| `suspicious` | The version 1 ground-truth label: `True` means suspicious; `False` means not suspicious. |
| `confidence` | Qualitative rule annotation; in this build it is `low` for all records, not a probability or independently measured confidence. |
| `reason` | Applied rule: `no_strong_spatial_conflict`, `large_jump_timing_uncertain`, `return_excursion_timing_uncertain`, `long_jump_time_plausible`, `return_time_plausible`, or `supported_transition_aba_b`. The last can override an earlier rule. |
| `prev_retained_step` | Previous row with `suspicious = False`, identified by `step`. Blank for suspicious rows and the first retained row. |
| `prev_retained_latitude` | Latitude of the previous retained row. Use for filtered-route plotting. |
| `prev_retained_longitude` | Longitude of the previous retained row. Use for filtered-route plotting. |
| `prev_retained_timestamp` | Original timestamp of the previous retained row. |

The retained-only CSV contains the same data and plotting fields for rows where `suspicious = False`. Connecting retained rows can bridge removed observations; it does not prove the resulting segment is correct.
