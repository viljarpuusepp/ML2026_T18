"""Shared feature generation and legacy v1 rule adapter."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .episode_features import distance

DEFAULT_V1_RULES = Path(__file__).resolve().with_name("v1_original_rules.txt")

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
        (e.end - e.start).dt.total_seconds().clip(lower=0),
    )

    return out[CLEAN_FEATURES]

def compile_v1(version="v5", rules_path=None):
    rules_path = rules_path or DEFAULT_V1_RULES
    source = rules_path.read_text(encoding="utf8")
    marker = "# Write all labeled rows."

    if marker not in source:
        raise ValueError("V1 script boundary not found")

    source = source.split(marker, 1)[0]
    source, input_count = re.subn(r"^P[ \t]*=.*$", "P = INPUT_PATH", source, flags=re.MULTILINE)
    source, output_count = re.subn(r"^OUT[ \t]*=.*$", "OUT = SCRATCH", source, flags=re.MULTILINE)
    multiplier = 'np.where(d.network.eq("4G"), 2.0, 1.0)'

    if input_count != 1 or output_count != 1 or multiplier not in source:
        raise ValueError("V1 source changed")

    source = source.replace(multiplier, "np.ones(len(d), dtype=float)", 1)

    if version == "v5":
        # V5 combines ISO and space-separated UTC timestamp strings.
        source = source.replace('pd.to_datetime(d.timestamp, errors="coerce")', 'pd.to_datetime(d.timestamp, errors="coerce", utc=True, format="mixed")', 1)
        source = source.replace('pd.to_datetime(e.start, errors="coerce")', 'pd.to_datetime(e.start, errors="coerce", utc=True, format="mixed")', 1)
        source = source.replace('pd.to_datetime(e.end, errors="coerce")', 'pd.to_datetime(e.end, errors="coerce", utc=True, format="mixed")', 1)

    return compile(source, str(rules_path), "exec")
