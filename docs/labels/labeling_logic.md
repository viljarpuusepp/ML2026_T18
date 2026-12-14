**DISCLAIMER: this document was modified using AI**

# Labeling logic for versions v1-v5

## Labeled v1: Trajectory filter with larger 4G uncertainty

The archived V1 reference uses twice the supplied `outer_radius` for rows where `network` is `4G`, and the supplied radius unchanged for `5G`. This 2? multiplier is a provisional assumption chosen to represent the requested larger 4G error; it is not measured or calibrated. Actual 4G and 5G cell accuracy varies, and the original radius may already capture that difference. The `network` field determines the multiplier, even where it disagrees with `rat_id`. The original `outer_radius` is preserved; `uncertainty_radius_multiplier` and `effective_outer_radius_m` show the value used.

The current labeling command defaults to the supplied radii (factor 1). Pass `--radius-multiplier-4g 2` to reproduce the historical reference. The effective radius applies to circular overlap, minimum separation, derived lower-bound speed, surrounding support and pattern rules. Episodes also split when network changes. Wider areas may suppress or alter patterns, so changing a radius does not guarantee that every individual label becomes less suspicious. The algorithm remains offline and timestamps may be wrong. The A ? B ? A ? B rule and other thresholds are as in the previous pattern-aware version.

Outputs include all labeled rows, retained rows, observed 10-second coverage, candidate filters and a sample for independent review. The retained file contains `prev_retained_*` coordinates for plotting. Filter performance uses provisional labels, not independent truth. The earlier results and source data are unchanged. See the [V1 reference](GROUND_TRUTH_v1.md) for checksums and the [replay notes](../replay-validation.md#truth-v1-labeling) for commands.


## Labeled v2 and v3

The standalone V2 replay reuses the saved manual jump labels because the original labeling procedure is unavailable. The [V3 experiment](../model_comparisons/truth_v3_model_comparison.md) documents how newly added manual marks and previous label origins were preserved.

## Labeled v4: pattern and transition reference labels

The pattern rule flags rows between a departure from a coordinate and a return within a 20-row window. The transition rule flags combinations of network-field changes that occur fewer than 20 times within the trajectory. The label archives are under `data/Gound truth/Labels v4/`. Both serve as references for the [V4 model comparison](../model_comparisons/teammate_v4_unsupervised.md), and V5 uses the pattern labels in its union. The [optional V4 label-generation steps](../replay-validation.md#teammate-v4-unsupervised-comparison) require the original trajectory CSVs and the historical notebook functions.

## Labeled v5: union of Truth v3 and v4 pattern labels

The record label `suspicious` is true if either Truth v3 marked the record suspicious or Marielin's v4 `labels_pattern` has `label=1`. The transition label set was not used. Existing labels and input files are unchanged.

Population: all v4 pattern records, including records outside the v3 application filter. Each v3 trajectory was matched with v4 by unique step, then checked by timestamp, coordinates, cell identifier, network, outer radius and available cell fields. The first dataset has no v4 counterpart and keeps its v3 labels.

`v3_label_available` and `v4_pattern_label_available` distinguish missing source labels from false. `v3_suspicious` and `v4_pattern_suspicious` hold source decisions (blank when unavailable); `v4_pattern`, `v4_source_index`, and `v5_label_sources` preserve context. Historical `label_source`, `v2_reference_*`, and `truth_v1_*` refer to earlier workflow decisions, not the final v5 union. For v4-only records, v3 historical columns are blank.

Each trajectory has labeled, retained and suspicious CSVs. Retained CSVs recalculate `prev_retained_*` in file order across the trajectory. `summary.csv` and `totals.json` contain counts; `input_manifest.json` records source hashes. All output row partitions were verified.
