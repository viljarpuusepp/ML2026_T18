"""Add the first labeled trajectory using the exact application allowlist."""

from pathlib import Path
import argparse
import hashlib
import json
import pandas as pd
import numpy as np

ROOT = Path(r"C:\Run\ut\Machine Learning\ReachU")
ALLOW = {"EMM", "ESM", "S1-AP", "S1-AP-VOICE", "5GMM", "5GSM", "Nsmf", "NG-AP"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=ROOT / "Data_track1.csv")
    parser.add_argument(
        "--labels",
        type=Path,
        default=ROOT / "Labeled/First dataset/ground_truth_v2_labeled.csv",
    )
    args = parser.parse_args()
    dataset = args.dataset
    target = dataset / "sources/Data_track1.csv"
    if target.exists():
        raise FileExistsError("First dataset already exists")
    original = pd.read_csv(args.raw, sep=";", decimal=",", low_memory=False)
    before = len(original)
    raw = original.dropna(how="all").copy()
    empty = before - len(raw)
    labels = pd.read_csv(args.labels, low_memory=False)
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
    t1 = pd.to_datetime(
        raw.timestamp, utc=True, format="mixed", errors="coerce"
    ).reset_index(drop=True)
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
    label = (
        aligned.suspicious.astype("string")
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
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
    data["v2_reference_origin"] = np.where(
        data.suspicious, "manual_true", "manual_false"
    )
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
    audit = pd.read_csv(dataset / "input_audit.csv")
    audit.loc[len(audit)] = {
        "trajectory_id": "Data_track1",
        "filtered_source": str(args.raw),
        "label_source_file": str(args.labels),
        "filtered_sha256": digest(args.raw),
        "label_sha256": digest(args.labels),
        "rows": len(data),
        "manual_rows": len(data),
        "duplicate_rows": 0,
        "rule_rows": 0,
        "suspicious": int(data.suspicious.sum()),
    }
    audit = audit.sort_values("trajectory_id")
    audit.to_csv(dataset / "input_audit.csv", index=False)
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
    (dataset / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
