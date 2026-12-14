"""Assemble consistent episode features without using labels as inputs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cell_features import FEATURES as CELL_FEATURES
from .cell_features import context_from_episode_rows
from .episode_features import FEATURES, episode_features
from .features import CLEAN_FEATURES, isolation_features


@dataclass
class Features:
    episode: np.ndarray
    isolation: np.ndarray
    row_episode: np.ndarray


class FeatureBuilder:
    names = FEATURES + CELL_FEATURES + [x + "_unknown" for x in CELL_FEATURES]
    isolation_names = CLEAN_FEATURES

    def transform(self, data):
        raw = data.copy()

        for col in ("indoor", "celltype_name"):
            if col not in raw:
                raw[col] = pd.NA

        rows, episodes = episode_features(raw)
        context = context_from_episode_rows(rows)

        if len(context) != len(episodes):
            raise ValueError("Episode feature boundaries differ")

        cells = context.to_numpy(dtype=np.float32)
        missing = ~np.isfinite(cells)
        matrix = np.column_stack(
            (
                episodes[FEATURES].to_numpy(dtype=np.float32),
                np.where(missing, 0, cells),
                missing.astype(np.float32),
            ),
        )

        isolation = isolation_features(episodes).to_numpy(dtype=np.float32)
        matrix[~np.isfinite(matrix)] = np.nan
        isolation[~np.isfinite(isolation)] = np.nan

        return Features(matrix, isolation, rows.episode_id.to_numpy(dtype=int) - 1)
