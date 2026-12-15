"""Reproduce the V4-pattern training and held-out comparisons."""
# AI generated
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score


def read_npz(path):
    with np.load(path) as arrays:
        return {key: arrays[key] for key in arrays.files}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def prepare(v4, v5, output):
    original = read_npz(v4 / "prepared/features.npz")
    data = read_npz(v5 / "prepared/features.npz")
    manifest = read_json(v5 / "prepared/manifest.json")
    if manifest["boundaries"] != read_json(v4 / "prepared/manifest.json")["boundaries"]:
        raise ValueError("V4 and V5 trajectory boundaries differ")

    for key in ("row_step", "row_group", "row_episode", "episode_group",
                "episode_x", "isolation_x", "v3_truth"):
        np.testing.assert_array_equal(original[key], data[key], err_msg=key)

    for key in ("pattern_label", "transition_label", "v3_available", "v3_manual"):
        data[key] = original[key]
    target = data["pattern_label"]
    if target.shape != data["truth"].shape or not np.isin(target, [0, 1]).all():
        raise ValueError("Expected one binary V4 pattern label per V5 input row")
    data["truth"] = target.astype(bool)

    output.mkdir(parents=True, exist_ok=False)
    prepared = output / "prepared"
    prepared.mkdir()
    np.savez(prepared / "features.npz", **data)
    manifest["truth_reference"] = "v4_pattern_label"
    write_json(prepared / "manifest.json", manifest)
    print(f"Prepared {len(target):,} V4 rows, including {target.sum():,} flagged", flush=True)


def train(repo, output, stage):
    root = str(output.resolve())
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(repo / "src") + (os.pathsep + existing if existing else "")
    if stage == "train-base":
        args = ["models.train_models", "--version", "v5", "--root", root]
        path = output / "model_run/model_metadata.json"
        edits = {"note": "V4 pattern target for KNN. Held-out predictions use trajectory folds."}
    else:
        args = ["models.ensembles.train_ensembles", "--root", root]
        path = output / "ensemble_run/metadata.json"
        edits = {
            "training": "V4 pattern labels",
            "selection": "F1 against V4 pattern labels in training-only inner trajectory folds",
        }
    subprocess.run([sys.executable, "-m", *args], cwd=repo, env=env, check=True)
    metadata = read_json(path)
    metadata.update(edits, sklearn_version=sklearn.__version__)
    write_json(path, metadata)


def unpack(archive, destination):
    seven_zip = shutil.which("7z") or shutil.which("7zz")
    if seven_zip:
        subprocess.run([seven_zip, "x", str(archive), f"-o{destination}"], check=True)
    else:
        tar = shutil.which("bsdtar") or shutil.which("tar")
        if tar is None:
            raise RuntimeError("Pass --dataset or install libarchive tar or 7-Zip")
        subprocess.run([tar, "-xf", str(archive), "-C", str(destination)], check=True)


def load_timestamps(sources, boundaries, data):
    timestamps = np.empty(len(data["row_step"]), dtype="datetime64[ns]")
    for item in boundaries:
        start, end = item["row_start"], item["row_end"]
        path = sources / f'{item["trajectory_id"]}.csv'
        frame = pd.read_csv(path, usecols=["step", "timestamp", "pattern_label", "transition_label"])
        for column, key in (("step", "row_step"), ("pattern_label", "pattern_label"),
                            ("transition_label", "transition_label")):
            np.testing.assert_array_equal(frame[column], data[key][start:end], err_msg=str(path))
        block = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
        timestamps[start:end] = block.to_numpy(dtype="datetime64[ns]")
    return timestamps


def evaluate(v4, v5, output, dataset):
    data = read_npz(output / "prepared/features.npz")
    boundaries = read_json(output / "prepared/manifest.json")["boundaries"]
    if dataset is not None:
        timestamps = load_timestamps(dataset / "sources", boundaries, data)
    elif (v4 / "dataset/sources").is_dir():
        timestamps = load_timestamps(v4 / "dataset/sources", boundaries, data)
    else:
        with TemporaryDirectory() as temporary:
            unpack(v4 / "dataset.7z", temporary)
            timestamps = load_timestamps(Path(temporary) / "dataset/sources", boundaries, data)

    old = read_npz(v4 / "model_run/oof_predictions.npz")
    base = read_npz(output / "model_run/oof_predictions.npz")
    trees = read_npz(output / "ensemble_run/oof_predictions.npz")
    np.testing.assert_array_equal(base["fold"], old["fold"])
    np.testing.assert_array_equal(trees["fold"], old["fold"])
    if set(old["fold"]) != set(range(1, 6)):
        raise ValueError("Expected five complete test folds")

    runs = [
        ("v4_archived", old,
         {"rare_cluster": None, "isolation_forest": "isolation_score"}),
    ]
    fitted = {**base, **trees}
    fitted["either_model"] = fitted["random_forest"] | fitted["hist_gradient_boosting"]
    fitted["both_models"] = fitted["random_forest"] & fitted["hist_gradient_boosting"]
    runs.append(("v4_pattern_fit", fitted, {
        "knn": "knn_score", "random_forest": "random_forest_score",
        "hist_gradient_boosting": "hist_gradient_boosting_score",
        "either_model": None, "both_models": None, "truth_v1": None, "reachu": None,
    }))

    with TemporaryDirectory() as temporary:
        v5_model = v5 / "model_run/oof_predictions.npz"
        if not v5_model.is_file():
            unpack(v5 / "model_run.7z", temporary)
            v5_model = Path(temporary) / "model_run/oof_predictions.npz"
        v5_base = read_npz(v5_model)
    v5_trees = read_npz(v5 / "ensemble_run/oof_predictions.npz")
    np.testing.assert_array_equal(v5_base["fold"], old["fold"])
    np.testing.assert_array_equal(v5_trees["fold"], old["fold"])
    v5_flags = {**v5_base, **v5_trees}
    v5_flags["either_model"] = v5_flags["random_forest"] | v5_flags["hist_gradient_boosting"]
    v5_flags["both_models"] = v5_flags["random_forest"] & v5_flags["hist_gradient_boosting"]
    runs.append(("v5_archived", v5_flags, {
        "rare_cluster": None, "isolation_forest": "isolation_score",
        "knn": "knn_score", "random_forest": "random_forest_score",
        "hist_gradient_boosting": "hist_gradient_boosting_score",
        "either_model": None, "both_models": None, "truth_v1": None, "reachu": None,
    }))

    all_rows = np.ones(len(timestamps), dtype=bool)
    refs = {
        "v4_pattern": (data["truth"], all_rows),
        "v4_transition": (data["transition_label"].astype(bool), all_rows),
        "v3_all_available": (data["v3_truth"], data["v3_available"]),
        "v3_direct_manual": (data["v3_truth"], data["v3_manual"]),
        "v5_union": ((data["v3_truth"] & data["v3_available"]) | data["truth"], all_rows),
    }

    metrics, coverage = [], []
    has_time = ~np.isnat(timestamps)
    for run, predictions, methods in runs:
        for method, score_key in methods.items():
            flags = predictions[method].astype(bool)
            scores = predictions[score_key] if score_key else None
            for reference, (truth, mask) in refs.items():
                y, p = truth[mask], flags[mask]
                tp = int((y & p).sum())
                fp = int((~y & p).sum())
                fn = int((y & ~p).sum())
                tn = int((~y & ~p).sum())
                continuous = scores is not None and np.unique(y).size == 2
                metrics.append({
                    "run": run, "method": method, "reference": reference, "records": len(y),
                    "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                    "precision": tp / (tp + fp) if tp + fp else np.nan,
                    "recall": tp / (tp + fn) if tp + fn else np.nan,
                    "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
                    "retention": (fn + tn) / len(y),
                    "roc_auc": roc_auc_score(y, scores[mask]) if continuous else np.nan,
                    "average_precision": average_precision_score(y, scores[mask]) if continuous else np.nan,
                })

            for interval in (10, 900):
                bins = timestamps.astype("int64") // (interval * 1_000_000_000)
                for item in boundaries:
                    sl = slice(item["row_start"], item["row_end"])
                    valid = has_time[sl]
                    occupied = np.unique(bins[sl][valid]).size
                    kept = np.unique(bins[sl][valid & ~flags[sl]]).size
                    coverage.append({
                        "run": run, "method": method, "trajectory": item["trajectory_id"],
                        "interval_seconds": interval, "occupied": occupied,
                        "kept": kept, "emptied": occupied - kept,
                    })

    results = output / "results"
    results.mkdir(exist_ok=True)
    pd.DataFrame(metrics).to_csv(results / "agreement_metrics.csv", index=False)
    by_trajectory = pd.DataFrame(coverage)
    by_trajectory.to_csv(results / "coverage_by_trajectory.csv", index=False)
    totals = by_trajectory.groupby(["run", "method", "interval_seconds"], as_index=False)[
        ["occupied", "kept", "emptied"]
    ].sum()
    totals["coverage"] = totals["kept"] / totals["occupied"]
    totals.to_csv(results / "coverage.csv", index=False)
    print(f"Metrics written to {results}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v4", type=Path, default=Path("artifacts/originals/teammate_v4_unsupervised"))
    parser.add_argument("--v5", type=Path, default=Path("artifacts/originals/truth_v5_model_comparison"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Optional unpacked V4 dataset folder containing sources/")
    parser.add_argument("--stage", choices=("all", "prepare", "train-base", "train-trees", "evaluate"), default="all")
    args = parser.parse_args()
    if args.stage in ("all", "prepare"):
        prepare(args.v4, args.v5, args.output)
    for stage in ("train-base", "train-trees"):
        if args.stage in ("all", stage):
            train(Path.cwd(), args.output, stage)
    if args.stage in ("all", "evaluate"):
        evaluate(args.v4, args.v5, args.output, args.dataset)


if __name__ == "__main__":
    main()
