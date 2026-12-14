"""Add the first labeled trajectory using the exact application allowlist."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from core.config import load_config
from core.file_io import digest
from core.paths import PROJECT_ROOT  #, DATA_DIR
from core.validation import validate_paths

ALLOW = {"EMM", "ESM", "S1-AP", "S1-AP-VOICE", "5GMM", "5GSM", "Nsmf", "NG-AP"}


def add_first_dataset(dataset: Path, raw_path: Path, labels_path: Path, target: Path, audit_path: Path, pbar=None) -> None:

    audit = pd.read_csv(audit_path)

    original = pd.read_csv(raw_path, sep=";", decimal=",", low_memory=False)
    before = len(original)
    raw = original.dropna(how="all").copy()
    empty = before - len(raw)

    labels = pd.read_csv(labels_path, low_memory=False)

    for name, d in [("raw", raw), ("labels", labels)]:
        step = pd.to_numeric(d.step, errors="coerce")
        if step.isna().any() or step.duplicated().any() or (step % 1 != 0).any():
            raise ValueError(f"{name} steps invalid")
        d["step"] = step.astype("int64")

    if len(raw) != len(labels) or set(raw.step) != set(labels.step):
        raise ValueError("First dataset steps differ")

    aligned = labels.set_index("step").loc[raw.step].reset_index()

    for field in ["latitude", "longitude"]:
        if not np.isclose(
            pd.to_numeric(raw[field], errors="coerce"),
            pd.to_numeric(aligned[field], errors="coerce"),
            atol=1e-7,
            rtol=0,
            equal_nan=True,
        ).all():
            raise ValueError(f"{field} mismatch")
    t1 = pd.to_datetime(raw.timestamp, utc=True, format="mixed", errors="coerce").reset_index(drop=True)
    t2 = pd.to_datetime(aligned.timestamp, utc=True, format="mixed", errors="coerce")

    if not (t1.eq(t2) | (t1.isna() & t2.isna())).all():
        raise ValueError("timestamp mismatch")
    if (
        not raw.application_name.fillna("")
        .reset_index(drop=True)
        .eq(aligned.application_name.fillna(""))
        .all()
    ):
        raise ValueError("application mismatch")

    # Validate every other original input field against its labeled counterpart.
    for field in raw.columns:
        if field == "timestamp":
            continue
        try:
            pd.testing.assert_series_equal(
                raw[field].reset_index(drop=True),
                aligned[field].reset_index(drop=True),
                check_dtype=False,
                check_names=False,
                check_exact=False,
                atol=1e-7,
                rtol=0,
            )
        except AssertionError as exc:
            raise ValueError(f"First dataset field mismatch: {field}") from exc

    label = (aligned.suspicious.astype("string").str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False}))
    if label.isna().any():
        raise ValueError("invalid first dataset label")

    raw = raw.reset_index(drop=True)
    raw["suspicious"] = label.to_numpy(dtype=bool)

    # Preserve labeled-file derived columns for audit; they are not independent input evidence.
    for c in ["Unnamed: 0", "timestamp_mod", "prev_latitude", "prev_longitude"]:
        if c in aligned:
            raw[c] = aligned[c].to_numpy()

    mask = raw.application_name.isin(ALLOW)
    data = raw.loc[mask].copy().reset_index(drop=True)
    data["indoor"] = pd.NA
    data["celltype_name"] = pd.NA
    data["v2_reference_suspicious"] = data.suspicious
    data["v2_reference_origin"] = np.where(data.suspicious, "manual_true", "manual_false")
    data["v2_manual_suspicious_count"] = data.suspicious.astype(int)
    data["v2_manual_not_suspicious_count"] = (~data.suspicious).astype(int)
    data["v2_assumed_not_suspicious_count"] = 0
    data["label_source"] = "manual_v2"
    data["truth_v1_suspicious"] = pd.NA
    data["truth_v1_confidence"] = pd.NA
    data["truth_v1_reason"] = pd.NA
    data["trajectory_id"] = "Data_track1"
    data["truth_v2_suspicious"] = data.suspicious
    data["label_origin"] = "manually_labeled"
    data.to_csv(target, index=False)

    if pbar is not None:
        pbar.update(1)

    # A separate unioned combined CSV preserves fields present in either dataset.
    paths = sorted((dataset / "sources").glob("*.csv"))
    cols = []
    for file in paths:
        for c in pd.read_csv(file, nrows=0).columns:
            if c not in cols:
                cols.append(c)
    combined = dataset / "training_dataset_combined.tmp.csv"
    for file in paths:
        d = pd.read_csv(file, low_memory=False).reindex(columns=cols)
        d.to_csv(combined, index=False, mode="a", header=not combined.exists())

    # Original combined file was produced by this build; replace only after success.
    combined.replace(dataset / "training_dataset.csv")

    if pbar is not None:
        pbar.update(1)

    audit.loc[len(audit)] = {
        "trajectory_id": "Data_track1",
        "filtered_source": str(raw_path),
        "label_source_file": str(labels_path),
        "filtered_sha256": digest(raw_path),
        "label_sha256": digest(labels_path),
        "rows": len(data),
        "manual_rows": len(data),
        "duplicate_rows": 0,
        "rule_rows": 0,
        "suspicious": int(data.suspicious.sum()),
    }
    audit = audit.sort_values("trajectory_id")
    audit.to_csv(audit_path, index=False)
    summary = {
        "trajectories": len(audit),
        **audit.select_dtypes("number").sum().astype(int).to_dict(),
        "first_raw_nonempty": len(raw),
        "first_empty_rows_skipped": empty,
        "first_filtered_rows": len(data),
        "first_excluded_rows": int((~mask).sum()),
        "first_excluded_suspicious": int(raw.loc[~mask, "suspicious"].sum()),
        "first_filter": "case-sensitive exact application allowlist",
    }
    (dataset / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")

    if pbar is not None:
        pbar.update(1)

    print(json.dumps(summary, indent=2), flush=True)


def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("add_first_dataset.json"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args(argv)

    paths = load_config(args.config)["paths"]
    dataset = args.dataset or PROJECT_ROOT / Path(paths["dataset"]).expanduser()
    raw_path = args.raw or PROJECT_ROOT / Path(paths["raw"]).expanduser()
    labels_path = args.labels or PROJECT_ROOT / Path(paths["labels"]).expanduser()


    target = dataset / "sources/Data_track1.csv"
    validate_paths(new={"First dataset": target})
    audit_path = dataset / "input_audit.csv"

    if pbar is not None:
        pbar.update(1)

    add_first_dataset(dataset, raw_path, labels_path, target, audit_path, pbar=pbar)


if __name__ == "__main__":
    with tqdm(total=4, desc="v2 first dataset", unit="stage") as pbar:
        main(pbar=pbar)
