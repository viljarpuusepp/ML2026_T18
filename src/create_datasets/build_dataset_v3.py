"""Build truth v3 population from the previously verified filtered trajectories."""
import json

import numpy as np
import pandas as pd

from core.dtype_conversions import boolvalues
from core.file_io import digest
from core.validation import validate_paths


def build_dataset(root, v2_sources, labels, base_prepared, *, pbar=None):

    dataset = root / "dataset"
    prepared = root / "prepared"

    validate_paths(
        files={
            "Previous feature manifest": base_prepared / "manifest.json",
            "Previous feature arrays": base_prepared / "features.npz",
            "First V3 label file": labels / "First dataset/ground_truth_v3_labeled.csv",
        },
        directories={"V2 sources": v2_sources},
        new={"V3 dataset": dataset, "V3 prepared directory": prepared},
    )

    manifest = json.loads((base_prepared / "manifest.json").read_text(encoding="utf-8"))

    if len(manifest["episode_features"]) != 35:
        raise ValueError("V3 requires the earlier 35-feature cell-context arrays")

    previous = np.load(base_prepared / "features.npz")
    (dataset / "sources").mkdir(parents=True)
    prepared.mkdir()

    all_truth = []
    all_manual = []
    audit = []

    boundaries = manifest["boundaries"]

    if pbar is not None:
        pbar.reset(total=len(boundaries))

    for group in boundaries:
        name = group["trajectory_id"]
        a, b = group["row_start"], group["row_end"]
        source = v2_sources/f"{name}.csv"
        target = labels/"First dataset/ground_truth_v3_labeled.csv" if name == "Data_track1" else labels / \
            name/f"{name}_labeled.csv"
        d = pd.read_csv(source, low_memory=False)
        lab = pd.read_csv(target, low_memory=False)

        if d.step.isna().any() or d.step.duplicated().any() or lab.step.isna().any() or lab.step.duplicated().any():
            raise ValueError(f"{name}: invalid or duplicate steps")

        if len(d) != b-a or not np.array_equal(d.step.to_numpy(), previous["row_step"][a:b]):
            raise ValueError(f"{name}: old feature/source mismatch")

        indexed = lab.set_index("step")
        missing = d.loc[~d.step.isin(indexed.index), "step"]

        if len(missing):
            raise ValueError(
                f"{name}: missing labeled steps: {missing.head().tolist()}")

        aligned = indexed.loc[d.step].reset_index()
        fields = ["rat_id", "eci_nci", "network", "latitude", "longitude", "geometry_type", "start_angle", "end_angle", "outer_radius", "inner_radius",
                  "cell_updated_flag", "device_interface_type", "server", "application_name", "message_name", "apn_name", "indoor", "celltype_name"]

        for col in fields:
            if col in d and col in aligned:
                try:
                    pd.testing.assert_series_equal(d[col].reset_index(drop=True), aligned[col].reset_index(
                        drop=True), check_dtype=False, check_names=False, check_exact=False, atol=1e-7, rtol=0)
                except AssertionError as exc:
                    raise ValueError(f"{name}: mismatch in {col}") from exc

        t1 = pd.to_datetime(d.timestamp, utc=True, format="mixed", errors="coerce")
        t2 = pd.to_datetime(aligned.timestamp, utc=True, format="mixed", errors="coerce")

        if not (t1.eq(t2) | (t1.isna() & t2.isna())).all():
            raise ValueError(f"{name}: timestamps differ")

        old = boolvalues(d.truth_v2_suspicious)
        new = boolvalues(aligned.suspicious)
        added = boolvalues(aligned.v3_added_suspicious)

        if not np.array_equal(new, old | added) or (old & added).any():
            raise ValueError(f"{name}: unexpected v3 label transition")
        if not np.array_equal(old, previous["truth"][a:b].astype(bool)):
            raise ValueError(
                f"{name}: old truth does not match base feature arrays")

        d["truth_v3_suspicious"] = new
        d["suspicious"] = new
        d["v3_added_suspicious"] = added
        d["v3_mark_sources"] = aligned.v3_mark_sources.fillna("").to_numpy()
        d["previous_label_source"] = d.label_source

        d.loc[added, "label_source"] = "manual_v3_additional"
        d.loc[added, "label_origin"] = "manually_labeled"

        d.to_csv(dataset/"sources"/f"{name}.csv", index=False)
        all_truth.append(new)
        all_manual.append(d.label_origin.eq("manually_labeled").to_numpy())
        audit.append(dict(trajectory_id=name, rows=len(d), old_suspicious=int(old.sum()), new_v3_manual=int(added.sum()), truth_v3_suspicious=int(new.sum()), direct_manual=int(d.label_origin.eq("manually_labeled").sum(
        )), duplicate_resolved=int(d.label_origin.eq("duplicate_resolved").sum()), truth_v1_rule=int(d.label_origin.eq("truth_v1_rule").sum()), old_source_sha256=digest(source), v3_label_sha256=digest(target)))

        if pbar is None:
            print(name, len(d), "new v3 manual", int(added.sum()), flush=True)
        else:
            pbar.set_postfix_str(name, refresh=False)
            pbar.update(1)

    cols = []

    for file in sorted((dataset/"sources").glob("*.csv")):
        for col in pd.read_csv(file, nrows=0).columns:
            if col not in cols:
                cols.append(col)

    for file in sorted((dataset/"sources").glob("*.csv")):
        frame = pd.read_csv(file, low_memory=False).reindex(columns=cols)
        fileout = dataset/"training_dataset.csv"
        frame.to_csv(fileout, index=False, mode="a", header=not fileout.exists())

    pd.DataFrame(audit).to_csv(dataset/"input_audit.csv", index=False)

    arrays = {key: previous[key] for key in previous.files}
    arrays["truth"] = np.concatenate(all_truth)
    arrays["manual"] = np.concatenate(all_manual)

    np.savez(prepared/"features.npz", **arrays)

    manifest["truth_reference"] = "truth_v3_suspicious"
    manifest["data_lineage"] = "Feature arrays reused from cell_context_unknown_comparison after step, raw field and timestamp validation."

    (prepared/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")

    first_labels = pd.read_csv(
        labels/"First dataset/ground_truth_v3_labeled.csv", low_memory=False)

    all_first_added = int(boolvalues(first_labels.v3_added_suspicious).sum())

    included_first_added = audit[0]["new_v3_manual"] if audit[0]["trajectory_id"] == "Data_track1" else next(
        x["new_v3_manual"] for x in audit if x["trajectory_id"] == "Data_track1")

    summary = {"trajectories": len(audit), "rows": int(sum(x["rows"] for x in audit)), "old_suspicious": int(sum(x["old_suspicious"] for x in audit)), "new_v3_manual": int(sum(x["new_v3_manual"] for x in audit)), "truth_v3_suspicious": int(sum(x["truth_v3_suspicious"] for x in audit)), "direct_manual": int(sum(
        x["direct_manual"] for x in audit)), "duplicate_resolved": int(sum(x["duplicate_resolved"] for x in audit)), "truth_v1_rule": int(sum(x["truth_v1_rule"] for x in audit)), "first_added_excluded_by_existing_allowlist": all_first_added-included_first_added, "first_filtered_records": next(x["rows"] for x in audit if x["trajectory_id"] == "Data_track1")}

    (dataset/"dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)

def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--v2-sources", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--base-prepared", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    config = args.config

    if config is None and not (args.root and args.v2_sources and args.labels and args.base_prepared):
        config = Path("v3_replay.json")

    config_paths = load_config(config)["paths"] if config else {}
    root = args.root or configured_path(config_paths, "root")
    v2_sources = args.v2_sources or configured_path(config_paths, "v2_sources")
    labels = args.labels or configured_path(config_paths, "labels")
    base_prepared = args.base_prepared or configured_path(config_paths, "base_prepared")

    if not (root and v2_sources and labels and base_prepared):
        parser.error("Provide the required paths as flags or configure paths.root, paths.v2_sources, paths.labels, paths.base_prepared")

    build_dataset(root, v2_sources, labels, base_prepared, pbar=pbar)


if __name__ == "__main__":
    with tqdm(desc="Build V3 dataset", unit="trajectory") as pbar:
        main(pbar=pbar)
