"""Fit an Isolation Forest to raw trajectory-derived episode features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

DEFAULT_ROOT = Path(r"C:\Run\ut\Machine Learning\ReachU")


def haversine(a, b, c, d):
    """Great-circle distance between latitude/longitude pairs in meters."""
    a, b, c, d = map(np.radians, (a, b, c, d))
    h = (
        np.sin((c - a) / 2) ** 2
        + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    )
    return 12742000 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_ROOT / "data_mod.csv"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--flag-fraction", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 < args.flag_fraction < 1:
        parser.error("--flag-fraction must be between 0 and 1")
    d = pd.read_csv(args.input)
    required = {
        "step",
        "eci_nci",
        "network",
        "timestamp",
        "latitude",
        "longitude",
    }
    if required - set(d.columns):
        parser.error(f"Missing columns: {sorted(required - set(d.columns))}")
    if d.empty or d.step.isna().any() or not d.step.is_unique:
        parser.error("Input must contain unique, nonmissing step values")
    d["_time"] = pd.to_datetime(d.timestamp, errors="coerce")
    d["episode_id"] = (
        d.eci_nci.ne(d.eci_nci.shift())
        | d.network.ne(d.network.shift())
        | d.latitude.ne(d.latitude.shift())
        | d.longitude.ne(d.longitude.shift())
    ).cumsum()
    e = (
        d.groupby("episode_id", sort=True)
        .agg(
            size=("step", "size"),
            lat=("latitude", "first"),
            lon=("longitude", "first"),
            start=("_time", "first"),
            end=("_time", "last"),
        )
        .reset_index()
    )
    features = pd.DataFrame(index=e.index)
    for side, offset in (("prev", 1), ("next", -1)):
        neighbor = e.shift(offset)
        dist = haversine(e.lat, e.lon, neighbor.lat, neighbor.lon)
        gap = (
            e.start - neighbor.end
            if side == "prev"
            else neighbor.start - e.end
        ).dt.total_seconds()
        features[f"{side}_log_center_distance_m"] = np.log1p(dist)
        features[f"{side}_log_gap_s"] = np.log1p(gap.clip(lower=0))
        features[f"{side}_nonpositive_gap"] = (gap <= 0).astype(int)
    features["log_episode_rows"] = np.log1p(e["size"])
    features["log_episode_duration_s"] = np.log1p(
        (e.end - e.start).dt.total_seconds().clip(lower=0)
    )
    split = int(len(d) * 0.7)
    while (
        split < len(d)
        and d.episode_id.iloc[split] == d.episode_id.iloc[split - 1]
    ):
        split += 1
    if not 0 < split < len(d):
        parser.error("Need at least one training and one holdout episode")
    train = e.episode_id < d.episode_id.iloc[split]
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        IsolationForest(n_estimators=200, random_state=42, n_jobs=-1),
    )
    model.fit(features.loc[train])
    train_score = -model.score_samples(features.loc[train])
    test_score = -model.score_samples(features.loc[~train])
    threshold = float(np.quantile(train_score, 1 - args.flag_fraction))
    e["isolation_forest_score"] = np.nan
    e.loc[train, "isolation_forest_score"] = train_score
    e.loc[~train, "isolation_forest_score"] = test_score
    e["isolation_forest_flagged"] = e.isolation_forest_score >= threshold
    e["isolation_forest_threshold"] = threshold
    for col in features:
        e["feature_" + col] = features[col]
    result = d.drop(columns="_time").merge(
        e.drop(columns=["lat", "lon", "start", "end"]),
        on="episode_id",
        validate="many_to_one",
        sort=False,
    )
    result["partition"] = np.where(
        np.arange(len(result)) < split, "training", "holdout"
    )
    kept = result.loc[~result.isolation_forest_flagged].copy()
    for col in ("step", "latitude", "longitude", "timestamp"):
        kept["prev_isolation_retained_" + col] = kept[col].shift()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_path = args.output_dir / "clean_isolation_labeled.csv"
    kept_path = args.output_dir / "clean_isolation_retained.csv"
    if all_path.exists() or kept_path.exists():
        raise FileExistsError("Output exists; select a new output directory")
    result.to_csv(all_path, index=False, mode="x")
    kept.to_csv(kept_path, index=False, mode="x")
    print(
        f"Rows: {len(result)}; retained: {len(kept)}; cutoff: {threshold:.6f}"
    )
    print(f"First holdout step: {d.step.iloc[split]}")


if __name__ == "__main__":
    main()
