"""Build a reproducible record-level v2 dataset from trajectory/day labels."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Run\ut\Machine Learning\ReachU")
INPUT_DIR = ROOT / "data filtered"
LABEL_DIR = ROOT / "Labeled"


def digest(path):
    d = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            d.update(chunk)
    return d.hexdigest()


def read_source(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        header = stream.readline()
    try:
        delimiter = csv.Sniffer().sniff(header, delimiters=",;").delimiter
    except csv.Error as exc:
        raise ValueError(f"{path}: cannot detect CSV delimiter") from exc
    df = pd.read_csv(
        path, sep=delimiter, decimal="," if delimiter == ";" else ".", low_memory=False
    )
    before = len(df)
    df = df.dropna(how="all").copy()
    if df.empty or "step" not in df:
        raise ValueError(f"{path}: missing steps or empty input")
    step = pd.to_numeric(df.step, errors="coerce")
    if step.isna().any() or (step % 1 != 0).any() or step.duplicated().any():
        raise ValueError(f"{path}: steps must be unique, nonmissing integers")
    df["step"] = step.astype("int64")
    return df, before - len(df)


def truth_values(x):
    mapping = {"true": True, "false": False, "1": True, "0": False}
    y = x.astype("string").str.strip().str.lower().map(mapping)
    if y.isna().any():
        raise ValueError("Missing or invalid suspicious label")
    return y.astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    output.mkdir(parents=True)
    sources = output / "sources"
    sources.mkdir()
    input_files = sorted(INPUT_DIR.glob("*.csv"))
    if not input_files:
        raise ValueError("No input CSVs")
    cols = []
    for path in input_files:
        frame, _ = read_source(path)
        for col in frame.columns:
            if col not in cols:
                cols.append(col)
    for extra in [
        "trajectory_id",
        "input_row",
        "truth_v2_suspicious",
        "label_origin",
        "label_source",
    ]:
        if extra in cols:
            raise ValueError(f"Input collides with {extra}")
        cols.append(extra)
    combined = output / "training_dataset.csv"
    details = []
    orphans = []
    for path in input_files:
        data, empty_rows = read_source(path)
        data["trajectory_id"] = path.stem
        data["input_row"] = np.arange(1, len(data) + 1, dtype="int64")
        data["truth_v2_suspicious"] = False
        data["label_origin"] = "assumed_not_suspicious"
        data["label_source"] = ""
        label_paths = (
            [LABEL_DIR / "First dataset" / "ground_truth_v2_labeled.csv"]
            if path.name == "Data_track1.csv"
            else sorted((LABEL_DIR / (path.stem + "_truth")).glob("*_labeled.csv"))
        )
        keys = pd.Index(data.step)
        assigned = np.zeros(len(data), dtype=bool)
        for label_path in label_paths:
            labels = pd.read_csv(label_path, low_memory=False)
            for col in ("step", "timestamp", "latitude", "longitude", "suspicious"):
                if col not in labels:
                    raise ValueError(f"{label_path}: missing {col}")
            ls = pd.to_numeric(labels.step, errors="coerce")
            if ls.isna().any() or (ls % 1 != 0).any() or ls.duplicated().any():
                raise ValueError(f"{label_path}: duplicate or invalid steps")
            labels["step"] = ls.astype("int64")
            flags = truth_values(labels.suspicious)
            index = keys.get_indexer(labels.step)
            for row in labels.loc[index < 0, ["step", "timestamp"]].itertuples(
                index=False
            ):
                orphans.append(
                    {
                        "trajectory_id": path.stem,
                        "step": row.step,
                        "timestamp": row.timestamp,
                        "label_file": str(label_path),
                        "reason": "step_not_in_filtered_input",
                    }
                )
            present = index >= 0
            ix = index[present]
            ref = labels.loc[present].reset_index(drop=True)
            if assigned[ix].any():
                raise ValueError(
                    f"{label_path}: duplicate assignments across label files"
                )
            matched = data.iloc[ix]
            for col in ("latitude", "longitude"):
                x = pd.to_numeric(matched[col], errors="coerce").to_numpy()
                y = pd.to_numeric(ref[col], errors="coerce").to_numpy()
                if not np.isclose(x, y, atol=1e-7, rtol=0, equal_nan=True).all():
                    raise ValueError(f"{label_path}: {col} mismatch")
            left = pd.to_datetime(
                matched.timestamp, utc=True, errors="coerce", format="mixed"
            ).reset_index(drop=True)
            right = pd.to_datetime(
                ref.timestamp, utc=True, errors="coerce", format="mixed"
            ).reset_index(drop=True)
            if not (left.eq(right) | (left.isna() & right.isna())).all():
                raise ValueError(f"{label_path}: timestamp mismatch")
            data.loc[data.index[ix], "truth_v2_suspicious"] = flags.loc[
                present
            ].to_numpy()
            data.loc[data.index[ix], "label_origin"] = "manually_labeled"
            data.loc[data.index[ix], "label_source"] = str(label_path)
            assigned[ix] = True
        data = data.reindex(columns=cols)
        data.to_csv(sources / (path.stem + ".csv"), index=False)
        data.to_csv(combined, mode="a", header=not combined.exists(), index=False)
        details.append(
            {
                "trajectory_id": path.stem,
                "source": str(path),
                "sha256": digest(path),
                "rows": len(data),
                "manual_rows": int(assigned.sum()),
                "assumed_rows": int((~assigned).sum()),
                "manual_suspicious": int(data.truth_v2_suspicious.sum()),
                "empty_rows_skipped": empty_rows,
                "label_files": len(label_paths),
            }
        )
        print(
            f"{path.stem}: {len(data):,} rows, {assigned.sum():,} manual, {data.truth_v2_suspicious.sum():,} suspicious",
            flush=True,
        )
    pd.DataFrame(details).to_csv(output / "input_audit.csv", index=False)
    pd.DataFrame(
        orphans, columns=["trajectory_id", "step", "timestamp", "label_file", "reason"]
    ).to_csv(output / "unmatched_label_rows.csv", index=False)
    summary = {
        "files": len(details),
        "rows": sum(x["rows"] for x in details),
        "manual_rows": sum(x["manual_rows"] for x in details),
        "assumed_rows": sum(x["assumed_rows"] for x in details),
        "manual_suspicious": sum(x["manual_suspicious"] for x in details),
        "unmatched_label_rows": len(orphans),
        "skipped_empty_rows": sum(x["empty_rows_skipped"] for x in details),
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
