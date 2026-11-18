"""Compatibility import for the shared episode feature implementation."""

from pathlib import Path
import sys

_root = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "pyproject.toml").is_file()
)
sys.path.insert(0, str(_root / "src"))
from trajectory_cleanup.episode_features import (
    FEATURES,
    distance,
    episode_features as _episode_features,
)


def episode_features(raw):
    """Use the mixed-format UTC parser introduced in the v5 experiment."""
    return _episode_features(raw, timestamp_format="mixed")
