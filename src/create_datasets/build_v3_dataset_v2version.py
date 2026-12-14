"""Match v3 filtered records to labels, preserving source and label provenance."""

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from core.config import configured_path, load_config
from core.file_io import digest
from core.validation import validate_paths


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


def build_dataset(paths: list[Path], output_dir: Path, label_root: Path, *, pbar=None) -> None:

    counts = []
    for path in paths:
        label_path = label_root / path.stem / f"{path.stem}_labeled.csv"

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
            raise ValueError(
                f"{path}: labels do not match filtered source: {e}") from e

        y = bools(aligned.suspicious, str(label_path))
        allowed = {"manual_v2",
                   "manual_v2_duplicate_any_suspicious", "truth_v1_rule"}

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
            },
        )

        d.to_csv(output_dir / "sources" / path.name, index=False)

        combined = output_dir / "training_dataset.csv"
        d.to_csv(combined, mode="a", header=not combined.exists(), index=False)

        counts.append(
            {
                "trajectory_id": path.stem,
                "filtered_source": str(path),
                "label_source_file": str(label_path),
                "filtered_sha256": digest(path),
                "label_sha256": digest(label_path),
                "rows": len(d),
                "manual_rows": int(d.label_source.eq("manual_v2").sum()),
                "duplicate_rows": int(
                    d.label_source.eq(
                        "manual_v2_duplicate_any_suspicious").sum(),
                ),
                "rule_rows": int(d.label_source.eq("truth_v1_rule").sum()),
                "suspicious": int(y.sum()),
            },
        )
        print(path.stem, len(d), "matched", flush=True)

    if pbar is not None:
        pbar.update(1)

    audit = pd.DataFrame(counts)
    audit.to_csv(output_dir / "input_audit.csv", index=False)

    (output_dir / "dataset_summary.json").write_text(
        json.dumps(
            {
                "trajectories": len(counts),
                **audit.select_dtypes("number").sum().astype(int).to_dict(),
            },
            indent=2,
        ),
        encoding="utf8",
    )

    if pbar is not None:
        pbar.update(1)

    print((output_dir / "dataset_summary.json").read_text())


def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("v2v3comp.json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    paths = load_config(args.config)["paths"]
    raw_dir = args.raw or configured_path(paths, "raw")
    label_root = args.labels or configured_path(paths, "labels")
    output_dir = args.output or configured_path(paths, "output")

    validate_paths(
        directories={"Filtered trajectories": raw_dir, "Trajectory labels": label_root},
        new={"Dataset output directory": output_dir},
    )

    (output_dir / "sources").mkdir(parents=True)

    paths = sorted(args.raw.glob("e_*.csv"))
    validate_paths(paths)

    if pbar is not None:
        pbar.update(1)

    build_dataset(raw_dir, output_dir, label_root, pbar=pbar)

if __name__ == "__main__":
    with tqdm(total=4, desc="v2v3 dataset build", unit="stage") as pbar:
        main(pbar=pbar)
