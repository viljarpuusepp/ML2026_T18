"""Export per-trajectory predictions, comparison inputs and agreement metrics."""

import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(next(p for p in _ProjectPath(__file__).resolve().parents if (p / "pyproject.toml").is_file()) / "src"))


from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
METHODS = ("rare_cluster", "isolation_forest", "knn", "truth_v1", "reachu")


def metrics(y, pred):
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    tn = int((~y & ~pred).sum())
    ratio = lambda a, b: a / b if b else np.nan
    return {
        "records": len(y),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "retention": ratio(tn + fn, len(y)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root
    out = root / "results"
    if out.exists():
        raise FileExistsError(f"Choose a clean results location: {out}")
    out.mkdir(parents=True)
    manifest = json.loads((root / "prepared/manifest.json").read_text())
    features = np.load(root / "prepared/features.npz")
    oof = np.load(root / "model_run/oof_predictions.npz")
    full = np.load(root / "model_run/full_fit_predictions.npz")
    y = features["truth"].astype(bool)
    manual = features["manual"].astype(bool)
    folds = oof["fold"]
    for data in (oof, full):
        for method in METHODS:
            assert len(data[method]) == len(y)
    rows = []
    for scope, data in [("out_of_fold", oof), ("full_fit", full)]:
        for method in METHODS:
            pred = data[method].astype(bool)
            for selection, mask in [
                ("all_labels", np.ones(len(y), dtype=bool)),
                ("manual_labels_only", manual),
            ]:
                rows.append(
                    {
                        "scope": scope,
                        "method": method,
                        "population": selection,
                        **metrics(y[mask], pred[mask]),
                    }
                )
                if scope == "out_of_fold":
                    for fold in range(1, 6):
                        part = mask & (folds == fold)
                        rows.append(
                            {
                                "scope": scope,
                                "method": method,
                                "population": f"{selection}_fold_{fold}",
                                **metrics(y[part], pred[part]),
                            }
                        )
    pd.DataFrame(rows).to_csv(out / "agreement_metrics.csv", index=False)
    coverage = []
    for group in manifest["boundaries"]:
        trajectory = group["trajectory_id"]
        start, end = group["row_start"], group["row_end"]
        df = pd.read_csv(
            root / "dataset/sources" / f"{trajectory}.csv", low_memory=False
        )
        assert len(df) == end - start
        assert np.array_equal(df["step"].to_numpy(), features["row_step"][start:end])
        assert np.array_equal(df.truth_v3_suspicious.astype(bool), y[start:end])
        # Preserve v3 label_source: it identifies manual, inferred and rule labels.
        compare = df[["step", "timestamp", "latitude", "longitude"]].copy()
        for short, data in [("oof", oof), ("full", full)]:
            for method in METHODS:
                compare[f"{short}_{method}_suspicious"] = data[method][
                    start:end
                ].astype(bool)
        cdir = out / "comparison"
        cdir.mkdir(exist_ok=True)
        compare.to_csv(cdir / f"{trajectory}_comparison.csv", index=False)
        times = pd.to_datetime(df.timestamp, format="mixed", utc=True, errors="coerce")
        bins = times.dt.floor("10s")
        total_bins = bins.nunique()
        for scope, data in [("out_of_fold", oof), ("full_fit", full)]:
            target = out / scope / trajectory
            target.mkdir(parents=True, exist_ok=True)
            for method in METHODS:
                pred = data[method][start:end].astype(bool)
                labeled = df.copy()
                # The standard suspicious field is the model decision. The
                # reference decision remains in truth_v2_suspicious.
                labeled["suspicious"] = pred
                labeled["model_suspicious"] = pred
                labeled["prediction_scope"] = scope
                if scope == "out_of_fold":
                    labeled["evaluation_fold"] = folds[start:end]
                if method == "knn":
                    labeled["knn_score"] = data["knn_score"][start:end]
                if method == "isolation_forest":
                    labeled["isolation_score"] = data["isolation_score"][start:end]
                if method == "rare_cluster":
                    labeled["cluster_id"] = data["cluster_id"][start:end]
                retained = labeled.loc[~pred]
                assert len(labeled) == len(df) and len(retained) + int(
                    pred.sum()
                ) == len(df)
                labeled.to_csv(target / f"{method}_labeled.csv", index=False)
                retained.to_csv(target / f"{method}_retained.csv", index=False)
                labeled.loc[pred].to_csv(target / f"{method}_suspicious.csv", index=False)
                saved = pd.read_csv(
                    target / f"{method}_labeled.csv",
                    usecols=["step", "model_suspicious", "suspicious"],
                    low_memory=False,
                )
                saved_retained = pd.read_csv(
                    target / f"{method}_retained.csv", usecols=["step"]
                )
                saved_suspicious = pd.read_csv(
                    target / f"{method}_suspicious.csv", usecols=["step", "suspicious"]
                )
                assert np.array_equal(saved_suspicious.step.to_numpy(), df.step.to_numpy()[pred])
                assert saved_suspicious.suspicious.astype(bool).all()
                assert np.array_equal(saved.step.to_numpy(), df.step.to_numpy())
                assert np.array_equal(saved.model_suspicious.to_numpy(dtype=bool), pred)
                assert np.array_equal(saved.suspicious.to_numpy(dtype=bool), pred)
                assert np.array_equal(
                    saved_retained.step.to_numpy(), df.step.to_numpy()[~pred]
                )
                kept_bins = bins.loc[~pred].nunique()
                coverage.append(
                    {
                        "trajectory_id": trajectory,
                        "scope": scope,
                        "method": method,
                        "observed_10s_intervals": total_bins,
                        "intervals_with_retained_record": kept_bins,
                        "intervals_without_retained_record": total_bins - kept_bins,
                        "missing_or_invalid_timestamps": int(times.isna().sum()),
                        "records": len(df),
                        "retained_records": len(retained),
                    }
                )
        print(f"Exported {trajectory}: {len(df):,} records", flush=True)
    pd.DataFrame(coverage).to_csv(out / "coverage_10_seconds.csv", index=False)
    from trajectory_cleanup.coverage import write_coverage

    write_coverage(root)
    print(f"Wrote results to {out}", flush=True)


if __name__ == "__main__":
    main()
