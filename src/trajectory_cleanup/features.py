"""Shared feature generation and legacy v1 rule adapter."""

from pathlib import Path
import numpy as np
import pandas as pd
from .episode_features import distance

HERE = Path(__file__).resolve().parent

CLEAN_FEATURES = [
    "prev_log_center_distance_m",
    "prev_log_gap_s",
    "prev_nonpositive_gap",
    "next_log_center_distance_m",
    "next_log_gap_s",
    "next_nonpositive_gap",
    "log_episode_rows",
    "log_episode_duration_s",
]


def isolation_features(e):
    out = pd.DataFrame(index=e.index)
    for side, offset in (("prev", 1), ("next", -1)):
        other = e.shift(offset)
        dist = distance(e.lat, e.lon, other.lat, other.lon)
        gap = (
            e.start - other.end if side == "prev" else other.start - e.end
        ).dt.total_seconds()
        out[f"{side}_log_center_distance_m"] = np.log1p(dist)
        out[f"{side}_log_gap_s"] = np.log1p(gap.clip(lower=0))
        out[f"{side}_nonpositive_gap"] = (gap <= 0).astype(int)
    out["log_episode_rows"] = np.log1p(e["size"])
    out["log_episode_duration_s"] = np.log1p(
        (e.end - e.start).dt.total_seconds().clip(lower=0)
    )
    return out[CLEAN_FEATURES]


def compile_v1():
    source = (HERE / "v1_original_rules.txt").read_text(encoding="utf8")
    marker = "# Write all labeled rows."
    if marker not in source:
        raise ValueError("V1 script boundary not found")
    source = source.split(marker, 1)[0]
    a = 'P = Path(r"C:\\Run\\ut\\Machine Learning\\ReachU\\data_mod.csv")'
    b = 'OUT = Path(__file__).resolve().parent / "trajectory_results_network_accuracy"'
    multiplier = 'np.where(d.network.eq("4G"), 2.0, 1.0)'
    if a not in source or b not in source or multiplier not in source:
        raise ValueError("V1 source changed")
    source = (
        source.replace(a, "P = INPUT_PATH", 1)
        .replace(b, "OUT = SCRATCH", 1)
        .replace(multiplier, "np.ones(len(d), dtype=float)", 1)
    )
    # V5 combines ISO and space-separated UTC timestamp strings.
    source = source.replace(
        'pd.to_datetime(d.timestamp, errors="coerce")',
        'pd.to_datetime(d.timestamp, errors="coerce", utc=True, format="mixed")',
        1,
    )
    source = source.replace(
        'pd.to_datetime(e.start, errors="coerce")',
        'pd.to_datetime(e.start, errors="coerce", utc=True, format="mixed")',
        1,
    )
    source = source.replace(
        'pd.to_datetime(e.end, errors="coerce")',
        'pd.to_datetime(e.end, errors="coerce", utc=True, format="mixed")',
        1,
    )
    return compile(source, str(HERE / "v1_original_rules.txt"), "exec")
