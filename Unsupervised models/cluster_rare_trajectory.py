"""Label trajectory records with the rare-cluster method.

Group consecutive records with matching cell ID, network and coordinates into
location episodes. Fit K-means and preprocessing on the first 70% of records,
moving the boundary to the end of an episode. An episode is suspicious if its
assigned cluster contains at most 5% of training episodes. Apply that decision
to every record in the episode, then export all records and retained records.

Usage (pandas, numpy and scikit-learn are required)::

    python cluster_rare_trajectory.py --input data_mod.csv --output-dir results

The output directory must not already exist. Outputs are cluster_labeled.csv,
cluster_retained.csv and model_summary.json. Original columns are retained;
cluster_suspicious is the new decision. The retained CSV also has previous-
retained step, timestamp, latitude and longitude columns for mapping.

Distances use supplied outer radii without a 4G multiplier and approximate
sectors as circles. Features use previous and future episodes in each partition,
so this is an offline method. Timestamps may be wrong and record order is not a
verified arrival-time clock. A flag means a rare pattern, not proof of error.
Training and holdout context are computed separately; the fitted model is not
saved and the script fits a new model on each input file. No ground-truth labels
are read or used to train the model.

Features are calculated per episode: previous and next center distances and
minimum area separations; minimum separation between the two neighbors; area
overlap indicators; the fractions of up to four episodes before and after that
overlap; episode row count, duration and invalid-duration indicator; adjacent
time gaps and nonpositive-gap indicators; minimum implied speeds for positive
gaps; and the largest supplied episode radius. Distances, positive gaps,
speeds, counts, durations and radius use log(1 + value). Missing values are
median-imputed with indicators, then robust-scaled using training data only.
The model fits eight clusters with ten initializations and random seed 42.

Inspect cluster_labeled.csv for all original records and decisions. In
cluster_retained.csv, plot the prev_cluster_retained_latitude/longitude fields
when drawing connections between retained rows. These lines may bridge gaps
created by the filter and do not establish the actual route.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

FEATURES = [
    "log_prev_center_m",
    "log_next_center_m",
    "log_prev_separation_m",
    "log_next_separation_m",
    "log_bridge_separation_m",
    "overlap_prev",
    "overlap_next",
    "support_before",
    "support_after",
    "log_episode_size",
    "log_duration_s",
    "duration_invalid",
    "log_prev_gap_s",
    "log_next_gap_s",
    "prev_gap_nonpositive",
    "next_gap_nonpositive",
    "log_prev_speed_kmh",
    "log_next_speed_kmh",
    "log_radius_m",
]


def distance(lat1, lon1, lat2, lon2):
    a, b, c, d = map(np.radians, (lat1, lon1, lat2, lon2))
    q = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 12742000 * np.arcsin(np.sqrt(np.clip(q, 0, 1)))


def episode_features(raw):
    """Build context independently in each partition, avoiding boundary leakage."""
    raw = raw.copy()
    raw["time"] = pd.to_datetime(raw.timestamp, errors="coerce", utc=True)
    raw["episode_id"] = (
        raw.eci_nci.ne(raw.eci_nci.shift())
        | raw.network.ne(raw.network.shift())
        | raw.latitude.ne(raw.latitude.shift())
        | raw.longitude.ne(raw.longitude.shift())
    ).cumsum()
    ep = (
        raw.groupby("episode_id", sort=True)
        .agg(
            size=("step", "size"),
            lat=("latitude", "first"),
            lon=("longitude", "first"),
            radius=("outer_radius", "max"),
            start=("time", "first"),
            end=("time", "last"),
            start_step=("step", "first"),
            end_step=("step", "last"),
        )
        .reset_index()
    )
    radius = pd.to_numeric(ep.radius, errors="coerce").where(lambda x: x >= 0)
    ep["radius"] = radius
    for side, shift in [("prev", 1), ("next", -1)]:
        other = ep.shift(shift)
        dist = distance(ep.lat, ep.lon, other.lat, other.lon)
        sep = (dist - ep.radius - other.radius).clip(lower=0)
        gap = (
            ep.start - other.end if side == "prev" else other.start - ep.end
        ).dt.total_seconds()
        speed = sep.div(gap.where(gap > 0)) * 3.6
        ep["log_" + side + "_center_m"] = np.log1p(dist)
        ep["log_" + side + "_separation_m"] = np.log1p(sep)
        ep["overlap_" + side] = np.where(sep.notna(), (sep == 0).astype(float), np.nan)
        ep["log_" + side + "_gap_s"] = np.log1p(gap.where(gap > 0))
        ep[side + "_gap_nonpositive"] = np.where(
            gap.notna(), (gap <= 0).astype(float), np.nan
        )
        ep["log_" + side + "_speed_kmh"] = np.log1p(speed)
    before, after = ep.shift(1), ep.shift(-1)
    bridge = (
        distance(before.lat, before.lon, after.lat, after.lon)
        - before.radius
        - after.radius
    ).clip(lower=0)
    ep["log_bridge_separation_m"] = np.log1p(bridge)
    for name, shifts in [("before", range(1, 5)), ("after", range(-1, -5, -1))]:
        count = np.zeros(len(ep))
        available = np.zeros(len(ep))
        for shift in shifts:
            other = ep.shift(shift)
            separation = (
                distance(ep.lat, ep.lon, other.lat, other.lon)
                - ep.radius
                - other.radius
            ).clip(lower=0)
            count += separation.eq(0).to_numpy()
            available += separation.notna().to_numpy()
        ep["support_" + name] = np.divide(
            count, available, out=np.full(len(ep), np.nan), where=available > 0
        )
    duration = (ep.end - ep.start).dt.total_seconds()
    ep["log_episode_size"] = np.log1p(ep["size"])
    ep["log_duration_s"] = np.log1p(duration.where(duration >= 0))
    ep["duration_invalid"] = (duration.isna() | (duration < 0)).astype(float)
    ep["log_radius_m"] = np.log1p(ep.radius)
    return raw, ep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source CSV")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory for the results"
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Output directory already exists; choose a new directory")
    d = pd.read_csv(args.input)
    required = {
        "step",
        "eci_nci",
        "network",
        "timestamp",
        "latitude",
        "longitude",
        "outer_radius",
    }
    missing = required - set(d.columns)
    if missing:
        parser.error(f"Missing required columns: {sorted(missing)}")
    added = {
        "time",
        "episode_id",
        "partition",
        "cluster_id",
        "cluster_suspicious",
        "centroid_distance",
        *FEATURES,
    }
    added.update(
        "prev_cluster_retained_" + col
        for col in ("step", "timestamp", "latitude", "longitude")
    )
    conflicts = added.intersection(d.columns)
    if conflicts:
        parser.error(f"Input already contains output columns: {sorted(conflicts)}")
    if len(d) < 2 or d.step.isna().any() or not d.step.is_unique:
        parser.error(
            "Input must contain at least two rows with unique, nonmissing steps"
        )
    for column in ("latitude", "longitude", "outer_radius"):
        d[column] = pd.to_numeric(d[column], errors="coerce")
    if (~d.latitude.between(-90, 90) | ~d.longitude.between(-180, 180)).any():
        parser.error("Every row must have valid latitude and longitude")
    if d.outer_radius.isna().any() or (d.outer_radius < 0).any():
        parser.error("Every row must have a nonnegative outer_radius in meters")
    episode_ids = (
        d.eci_nci.ne(d.eci_nci.shift())
        | d.network.ne(d.network.shift())
        | d.latitude.ne(d.latitude.shift())
        | d.longitude.ne(d.longitude.shift())
    ).cumsum()
    split = int(len(d) * 0.7)
    while split < len(d) and episode_ids.iloc[split] == episode_ids.iloc[split - 1]:
        split += 1
    if not 0 < split < len(d):
        parser.error("Need both training and holdout episodes")
    train_rows, train = episode_features(d.iloc[:split])
    holdout_rows, holdout = episode_features(d.iloc[split:])
    if len(train) < 8:
        parser.error("At least eight training episodes are required")
    transform = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), RobustScaler()
    )
    x_train = transform.fit_transform(train[FEATURES])
    x_holdout = transform.transform(holdout[FEATURES])
    model = KMeans(n_clusters=8, n_init=10, random_state=42)
    train_clusters = model.fit_predict(x_train)
    holdout_clusters = model.predict(x_holdout)
    counts = pd.Series(train_clusters).value_counts().reindex(range(8), fill_value=0)
    rare_clusters = counts[counts / len(train) <= 0.05].index.to_list()
    outputs = []
    for label, raw, ep, x, clusters in [
        ("training", train_rows, train, x_train, train_clusters),
        ("holdout", holdout_rows, holdout, x_holdout, holdout_clusters),
    ]:
        ep["cluster_id"] = clusters
        ep["centroid_distance"] = model.transform(x).min(axis=1)
        ep["cluster_suspicious"] = np.isin(clusters, rare_clusters)
        raw["partition"] = label
        outputs.append(
            raw.drop(columns="time").merge(
                ep.drop(
                    columns=[
                        "size",
                        "lat",
                        "lon",
                        "radius",
                        "start",
                        "end",
                        "start_step",
                        "end_step",
                    ]
                ),
                on="episode_id",
                how="left",
                validate="many_to_one",
                sort=False,
            )
        )
    labeled = pd.concat(outputs, ignore_index=True)
    if (
        labeled.step.tolist() != d.step.tolist()
        or labeled.cluster_suspicious.isna().any()
    ):
        raise RuntimeError("Output records failed the source coverage check")
    retained = labeled.loc[~labeled.cluster_suspicious].copy()
    for col in ("step", "timestamp", "latitude", "longitude"):
        retained["prev_cluster_retained_" + col] = retained[col].shift()
    summary = {
        "input": str(args.input),
        "rows": len(labeled),
        "flagged_rows": int(labeled.cluster_suspicious.sum()),
        "retained_rows": len(retained),
        "training_rows": split,
        "holdout_first_step": str(d.step.iloc[split]),
        "training_episodes": len(train),
        "holdout_episodes": len(holdout),
        "training_cluster_episode_counts": counts.to_dict(),
        "rare_cluster_ids": rare_clusters,
        "rare_cluster_fraction": 0.05,
        "n_clusters": 8,
        "n_init": 10,
        "random_state": 42,
        "feature_names": FEATURES,
        "note": "Unsupervised rare-cluster flags; not proof of wrong location.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    labeled.to_csv(args.output_dir / "cluster_labeled.csv", index=False)
    retained.to_csv(args.output_dir / "cluster_retained.csv", index=False)
    (args.output_dir / "model_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    print(
        f"Rows: {len(labeled)}; flagged: {summary['flagged_rows']}; "
        f"retained: {len(retained)}"
    )
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
