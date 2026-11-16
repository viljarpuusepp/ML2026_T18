"""Match v3 filtered records to labels, preserving source and label provenance."""

from pathlib import Path
import argparse
import hashlib
import json
import pandas as pd

ROOT = Path(r"C:\Run\ut\Machine Learning\ReachU")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bools(series, label):
    result = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
    if result.isna().any():
        raise ValueError(f"{label}: missing/invalid labels")
    return result.astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "v3_data_filtered")
    parser.add_argument("--labels", type=Path, default=ROOT / "Labeled")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    (args.output / "sources").mkdir(parents=True)
    paths = sorted(args.raw.glob("e_*.csv"))
    if not paths:
        raise ValueError("No filtered trajectory CSVs")
    counts = []
    for path in paths:
        label_path = args.labels / path.stem / f"{path.stem}_labeled.csv"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label file: {label_path}")
        raw = pd.read_csv(path, low_memory=False)
        labels = pd.read_csv(label_path, low_memory=False)
        for name, d in [("filtered", raw), ("labels", labels)]:
            if d.step.isna().any() or d.step.duplicated().any():
                raise ValueError(f"{path}: invalid {name} step")
        if len(labels) != len(raw) or set(labels.step) != set(raw.step):
            raise ValueError(f"{path}: label/filtered steps differ")
        if not set(raw.columns).issubset(labels.columns):
            raise ValueError(f"{path}: label source fields missing")
        aligned = labels.set_index("step").loc[raw.step].reset_index()
        try:
            pd.testing.assert_frame_equal(
                raw.reset_index(drop=True),
                aligned[raw.columns].reset_index(drop=True),
                check_dtype=False,
                check_exact=False,
                atol=1e-7,
                rtol=0,
            )
        except AssertionError as e:
            raise ValueError(f"{path}: labels do not match filtered source: {e}") from e
        y = bools(aligned.suspicious, str(label_path))
        allowed = {"manual_v2", "manual_v2_duplicate_any_suspicious", "truth_v1_rule"}
        if not set(aligned.label_source).issubset(allowed):
            raise ValueError(f"{path}: unknown label source")
        d = aligned.copy()
        d["trajectory_id"] = path.stem
        d["truth_v2_suspicious"] = y.to_numpy()
        d["label_origin"] = d.label_source.map(
            {
                "manual_v2": "manually_labeled",
                "manual_v2_duplicate_any_suspicious": "duplicate_resolved",
                "truth_v1_rule": "truth_v1_rule",
            }
        )
        d.to_csv(args.output / "sources" / path.name, index=False)
        combined = args.output / "training_dataset.csv"
        d.to_csv(combined, mode="a", header=not combined.exists(), index=False)
        counts.append(
            {
                "trajectory_id": path.stem,
                "filtered_source": str(path),
                "label_source_file": str(label_path),
                "filtered_sha256": sha256(path),
                "label_sha256": sha256(label_path),
                "rows": len(d),
                "manual_rows": int(d.label_source.eq("manual_v2").sum()),
                "duplicate_rows": int(
                    d.label_source.eq("manual_v2_duplicate_any_suspicious").sum()
                ),
                "rule_rows": int(d.label_source.eq("truth_v1_rule").sum()),
                "suspicious": int(y.sum()),
            }
        )
        print(path.stem, len(d), "matched", flush=True)
    audit = pd.DataFrame(counts)
    audit.to_csv(args.output / "input_audit.csv", index=False)
    (args.output / "dataset_summary.json").write_text(
        json.dumps(
            {
                "trajectories": len(counts),
                **audit.select_dtypes("number").sum().astype(int).to_dict(),
            },
            indent=2,
        ),
        encoding="utf8",
    )
    print((args.output / "dataset_summary.json").read_text())


if __name__ == "__main__":
    main()
