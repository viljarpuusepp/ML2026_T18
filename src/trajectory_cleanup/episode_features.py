"""Episode features shared with the rare-cluster model."""

import numpy as np
import pandas as pd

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
    q = np.sin((c - a) / 2) ** 2 + np.cos(a) * \
        np.cos(c) * np.sin((d - b) / 2) ** 2
    return 12742000 * np.arcsin(np.sqrt(np.clip(q, 0, 1)))


def episode_features(raw, timestamp_format="mixed"):
    """Build context independently in each partition, avoiding boundary leakage."""
    raw = raw.copy()

    raw["time"] = pd.to_datetime(
        raw.timestamp, errors="coerce", utc=True, format=timestamp_format,
    )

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
        ep["overlap_" + side] = np.where(sep.notna(),
                                         (sep == 0).astype(float), np.nan)
        ep["log_" + side + "_gap_s"] = np.log1p(gap.where(gap > 0))
        ep[side + "_gap_nonpositive"] = np.where(
            gap.notna(), (gap <= 0).astype(float), np.nan,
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
            count, available, out=np.full(len(ep), np.nan), where=available > 0,
        )

    duration = (ep.end - ep.start).dt.total_seconds()

    ep["log_episode_size"] = np.log1p(ep["size"])
    ep["log_duration_s"] = np.log1p(duration.where(duration >= 0))
    ep["duration_invalid"] = (duration.isna() | (duration < 0)).astype(float)
    ep["log_radius_m"] = np.log1p(ep.radius)

    return raw, ep


def legacy_episode_features(raw):
    """Retain timestamp parsing used before mixed-format v5 inputs."""
    return episode_features(raw, timestamp_format=None)
