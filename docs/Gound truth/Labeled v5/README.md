# Labeled v5: union of Truth v3 and v4 pattern labels

The record label `suspicious` is true if either Truth v3 marked the record suspicious or Marielin's v4 `labels_pattern` has `label=1`. The transition label set was not used. Existing labels and input files are unchanged.

Population: all v4 pattern records, including records outside the v3 application filter. Each v3 trajectory was matched with v4 by unique step, then checked by timestamp, coordinates, cell identifier, network, outer radius and available cell fields. The first dataset has no v4 counterpart and keeps its v3 labels.

`v3_label_available` and `v4_pattern_label_available` distinguish missing source labels from false. `v3_suspicious` and `v4_pattern_suspicious` hold source decisions (blank when unavailable); `v4_pattern`, `v4_source_index`, and `v5_label_sources` preserve context. Historical `label_source`, `v2_reference_*`, and `truth_v1_*` refer to earlier workflow decisions, not the final v5 union. For v4-only records, v3 historical columns are blank.

Each trajectory has labeled, retained and suspicious CSVs. Retained CSVs recalculate `prev_retained_*` in file order across the trajectory. `summary.csv` and `totals.json` contain counts; `input_manifest.json` records source hashes. All output row partitions were verified.
