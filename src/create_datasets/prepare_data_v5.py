"""Prepare all 23 newer V5 trajectories, with independently tracked V3 labels."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from tqdm import tqdm

from core.config import configured_path, load_config
from core.dtype_conversions import boolvalues
from core.file_io import digest
from core.validation import validate_paths
from trajectory_cleanup.features import compile_v1

RAW = ["step", "rat_id", "eci_nci", "network", "latitude", "longitude", "indoor", "geometry_type", "start_angle", "end_angle", "outer_radius",
       "inner_radius", "cell_updated_flag", "device", "tac", "device_interface_type", "server", "application_name", "message_name", "celltype_name", "apn_name"]

def prepare_data(root, labels, v4_root, *, rules_path=None, scratch_dir=None, pbar=None):

    dataset = root / "dataset"
    prepared = root / "prepared"
    v4_prepared = v4_root / "prepared"
    validate_paths(
        files={"V4 manifest": v4_prepared / "manifest.json", "V4 features": v4_prepared / "features.npz"},
        directories={"V5 labels": labels, "V4 sources": v4_root / "dataset/sources"},
        new={"V5 dataset": dataset, "V5 prepared directory": prepared},
    )

    manifest = json.loads((v4_prepared / "manifest.json").read_text(encoding="utf-8"))
    z = np.load(v4_prepared / "features.npz")
    v1_code = compile_v1("v5", rules_path)

    (dataset / "sources").mkdir(parents=True)
    prepared.mkdir()
    if scratch_dir is not None:
        scratch_dir.mkdir(parents=True, exist_ok=True)

    ys = []
    manual = []
    v3truth = []
    v1 = []
    reach = []
    audit = []

    boundaries = manifest["boundaries"]
    if pbar is not None:
        pbar.reset(total=len(boundaries))

    for i, b in enumerate(boundaries):
        name = b["trajectory_id"]
        a, c = b["row_start"], b["row_end"]
        src = labels / name/(name+"_labeled.csv")
        old = v4_root / "dataset/sources"/f"{name}.csv"
        d = pd.read_csv(src, low_memory=False)
        previous = pd.read_csv(old, low_memory=False)

        if len(d) != c-a or not np.array_equal(d.step.to_numpy(), z["row_step"][a:c]) or not d.step.is_unique:
            raise ValueError(f"{name}: step alignment failed")

        try:
            pd.testing.assert_frame_equal(d[RAW].reset_index(drop=True), previous[RAW].reset_index(
                drop=True), check_dtype=False, check_exact=False, atol=1e-7, rtol=0)
        except AssertionError as e:
            raise ValueError(f"{name}: raw feature/source mismatch") from e

        t1 = pd.to_datetime(d.timestamp, utc=True, format="mixed", errors="coerce")
        t2 = pd.to_datetime(previous.timestamp, utc=True,
                            format="mixed", errors="coerce")

        if not (t1.eq(t2) | (t1.isna() & t2.isna())).all():
            raise ValueError(f"{name}: timestamp mismatch")

        y = boolvalues(d.suspicious).to_numpy(dtype=bool)
        has_v3 = boolvalues(d.v3_label_available).to_numpy(dtype=bool)
        oldtruth = boolvalues(d.v3_suspicious, nullable=True)

        if oldtruth[has_v3].isna().any() or oldtruth[~has_v3].notna().any():
            raise ValueError(f"{name}: invalid v3 availability")

        v4 = boolvalues(d.v4_pattern_suspicious).to_numpy(dtype=bool)
        v3known = oldtruth.fillna(False).to_numpy(dtype=bool)

        if not np.array_equal(y, v3known | v4):
            raise ValueError(f"{name}: V5 union mismatch")

        if not np.array_equal(has_v3, z["v3_available"][a:c]) or not np.array_equal(v3known, z["v3_truth"][a:c]):
            raise ValueError(f"{name}: V3 reference mismatch")

        # Keep V3 manual-reference outcomes distinct from the V5 union target.
        ismanual = z["v3_manual"][a:c].astype(bool)
        d["truth_v5_suspicious"] = y
        d["v3_direct_manual"] = ismanual
        d["trajectory_id"] = name

        d.to_csv((dataset / "sources" / name).with_suffix(".csv"), index=False)

        ys.append(y)
        manual.append(ismanual)
        v3truth.append(v3known)
        keep = d.cell_updated_flag.isna() & d.apn_name.ne("ims")
        reach.append((~keep).to_numpy(dtype=bool))

        with TemporaryDirectory(prefix="v1-", dir=scratch_dir or prepared) as temporary:
            scratch = Path(temporary)
            tmp = scratch / "input.csv"
            d.drop(columns=["suspicious"], errors="ignore").to_csv(tmp, index=False)
            scope = {"INPUT_PATH": tmp, "SCRATCH": scratch}
            exec(v1_code, scope)

        d1 = scope["d"]
        if d1.step.tolist() != d.step.tolist():
            raise ValueError(f"{name}: V1 changed row order")

        v1.append(d1.suspicious.to_numpy(dtype=bool))

        audit.append({"trajectory": name, "records": len(d), "v5_suspicious": int(y.sum()), "v3_available": int(has_v3.sum()), "v3_direct_manual": int(ismanual.sum(
        )), "v3_direct_manual_suspicious": int((ismanual & v3known).sum()), "v4_suspicious": int(v4.sum()), "v5_sha256": digest(src), "v4_feature_source_sha256": digest(old)})

        if pbar is None:
            print(f"{i+1}/{len(boundaries)} {name}: {len(d):,} records", flush=True)
        else:
            pbar.set_postfix_str(name, refresh=False)
            pbar.update(1)

    arrays = {key: z[key] for key in ["episode_x", "isolation_x",
                                    "episode_group", "row_episode", "row_group", "row_step"]}

    arrays["truth"] = np.concatenate(ys)
    arrays["manual"] = np.concatenate(manual)
    arrays["v3_truth"] = np.concatenate(v3truth)
    arrays["v1"] = np.concatenate(v1)
    arrays["truth_v1"] = arrays["v1"]
    arrays["reachu"] = np.concatenate(reach)
    np.savez(prepared / "features.npz", **arrays)

    manifest["truth_reference"] = "truth_v5_suspicious"
    manifest["feature_source"] = "teammate_v4_unsupervised after checking all feature inputs"
    manifest["first_dataset_excluded"] = True
    manifest["application_filter"] = "none"
    manifest["v4_feature_arrays_sha256"] = digest(v4_prepared / "features.npz")

    (prepared / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")

    pd.DataFrame(audit).to_csv(dataset / "input_audit.csv", index=False)

    print("Prepared", len(arrays["truth"]), "records;", int(arrays["truth"].sum()), "V5 suspicious;", int(
        arrays["manual"].sum()), "V3 direct-manual reference records.", flush=True)

def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("v5_replay.json"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--v4-root", type=Path)
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args(argv)

    config = args.config

    config_paths = load_config(config)["paths"] if config else {}
    root = args.root or configured_path(config_paths, "root")
    labels = args.labels or configured_path(config_paths, "labels")
    v4_root = args.v4_root or configured_path(config_paths, "v4_root")

    if not (root and labels and v4_root):
        parser.error("Provide the required paths as flags or configure paths.root, paths.labels, paths.v4_root")

    prepare_data(
        root, labels, v4_root,
        rules_path=args.rules or configured_path(config_paths, "v1_rules"),
        scratch_dir=args.scratch or configured_path(config_paths, "scratch"),
        pbar=pbar,
    )

if __name__ == "__main__":
    with tqdm(desc="Prepare V5 dataset", unit="trajectory") as pbar:
        main(pbar=pbar)
