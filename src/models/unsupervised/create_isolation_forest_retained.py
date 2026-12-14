"""Fit the ReachU Isolation Forest and write retained trajectory records.

Example: python create_isolation_forest_retained.py
Use --input and --output to choose other paths. The model uses later episodes,
so this is an offline workflow. The input must already be in trajectory order.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from core.paths import ARTIFACTS_DIR, DATA_DIR

DEFAULT_INPUT = DATA_DIR / "data_mod.csv"
DEFAULT_OUTPUT = ARTIFACTS_DIR / "isolation_forest_retained.csv"

def distance(lat1, lon1, lat2, lon2):
    """Return great-circle center distances in meters."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 12742000 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def create_filtered(input_path, output_path):
    """Fit on the first 70% of rows and retain episodes below cutoff."""
    raw = pd.read_csv(input_path)
    required = {
        "step",
        "timestamp",
        "eci_nci",
        "network",
        "latitude",
        "longitude",
        "outer_radius",
    }
    missing = required.difference(raw.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if raw.empty or raw.step.isna().any() or not raw.step.is_unique:
        raise ValueError("Input must have rows and unique nonmissing steps")

    raw["timestamp_parsed"] = pd.to_datetime(raw.timestamp, errors="coerce")
    raw["radius_effective_m"] = raw.outer_radius * np.where(
        raw.network.eq("4G"), 2.0, 1.0,
    )

    raw["episode_id"] = (
        raw.eci_nci.ne(raw.eci_nci.shift())
        | raw.latitude.ne(raw.latitude.shift())
        | raw.longitude.ne(raw.longitude.shift())
        | raw.network.ne(raw.network.shift())
    ).cumsum()

    episodes = (
        raw.groupby("episode_id", sort=True)
        .agg(
            first_step=("step", "first"),
            last_step=("step", "last"),
            records=("step", "size"),
            lat=("latitude", "first"),
            lon=("longitude", "first"),
            radius=("radius_effective_m", "max"),
            first_time=("timestamp_parsed", "first"),
            last_time=("timestamp_parsed", "last"),
        )
        .reset_index()
    )

    features = pd.DataFrame(index=episodes.index)

    for side, shift in (("prev", 1), ("next", -1)):
        neighbor = episodes.shift(shift)
        meters = distance(
            episodes.lat, episodes.lon, neighbor.lat, neighbor.lon,
        )
        separation = np.maximum(0, meters - episodes.radius - neighbor.radius)
        gap = (
            episodes.first_time - neighbor.last_time
            if side == "prev"
            else neighbor.first_time - episodes.last_time
        ).dt.total_seconds()
        speed = separation / gap.where(gap > 0) * 3.6
        features[side + "_log_separation"] = np.log1p(separation)
        features[side + "_log_time_gap"] = np.log1p(gap.clip(lower=0))
        features[side + "_log_min_speed"] = np.log1p(speed.clip(upper=1000000))
        features[side + "_nonpositive_time"] = (gap <= 0).astype(int)

    bridge = distance(
        episodes.lat.shift(1),
        episodes.lon.shift(1),
        episodes.lat.shift(-1),
        episodes.lon.shift(-1),
    )

    bridge_sep = np.maximum(
        0, bridge - episodes.radius.shift(1) - episodes.radius.shift(-1),
    )

    features["neighbor_bridge_log_separation"] = np.log1p(bridge_sep)
    features["log_radius"] = np.log1p(episodes.radius.clip(lower=0))
    features["log_episode_rows"] = np.log1p(episodes.records)
    features["log_episode_duration"] = np.log1p(
        (episodes.last_time - episodes.first_time)
        .dt.total_seconds()
        .clip(lower=0),
    )

    # Keep episodes together when dividing the first 70% from the remainder.
    split = int(len(raw) * 0.7)

    while (
        split < len(raw)
        and raw.episode_id.iloc[split] == raw.episode_id.iloc[split - 1]
    ):
        split += 1

    if split <= 0 or split >= len(raw):
        raise ValueError("Need at least one training and one holdout episode")

    first_holdout_episode = raw.episode_id.iloc[split]
    train_mask = episodes.episode_id < first_holdout_episode

    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        IsolationForest(n_estimators=200, random_state=42, n_jobs=-1),
    )

    model.fit(features.loc[train_mask])

    # Match the original experiment: score training and holdout separately.
    train_scores = -model.score_samples(features.loc[train_mask])
    holdout_scores = -model.score_samples(features.loc[~train_mask])
    threshold = float(np.quantile(train_scores, 0.95))
    episodes["isolation_forest_score"] = np.nan
    episodes.loc[train_mask, "isolation_forest_score"] = train_scores
    episodes.loc[~train_mask, "isolation_forest_score"] = holdout_scores
    episodes["isolation_forest_flagged"] = (
        episodes.isolation_forest_score >= threshold
    )
    episodes["isolation_forest_threshold"] = threshold

    for col in features:
        episodes["feature_" + col] = features[col]

    rows = raw.drop(columns=["timestamp_parsed"]).merge(
        episodes.drop(
            columns=["lat", "lon", "radius", "first_time", "last_time"],
        ),
        on="episode_id",
        validate="many_to_one",
        sort=False,
    )

    rows["partition"] = np.where(
        np.arange(len(rows)) < split, "training", "holdout",
    )

    retained = rows.loc[~rows.isolation_forest_flagged].copy()

    for column in ("step", "latitude", "longitude", "timestamp"):
        retained["prev_isolation_retained_" + column] = retained[
            column
        ].shift()

    if output_path.resolve() == input_path.resolve():
        raise ValueError("Output path must differ from input path")

    # Avoid silently replacing prior results; choose a new output path.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    retained.to_csv(output_path, index=False, mode="x")
    print(f"Read {len(rows)} records; retained {len(retained)}.")
    print(f"Threshold: {threshold:.6f}; output: {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    create_filtered(args.input, args.output)

if __name__ == "__main__":
    main()
