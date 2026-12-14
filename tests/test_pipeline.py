"""Focused tests for configuration, grouping and retained record semantics."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trajectory_cleanup.config import ProjectConfig
from trajectory_cleanup.feature_builder import FeatureBuilder
from trajectory_cleanup.models import ModelTrainer
from trajectory_cleanup.pipelines import boolean_labels, metrics, save_records


class PipelineTests(unittest.TestCase):
    def test_config_override_and_unknown_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "paths": {"project_root": tmp, "output_dir": "out"},
                        "training": {"outer_folds": 5},
                    },
                ),
            )
            config = ProjectConfig.load(path, ["training.outer_folds=3"])
            self.assertEqual(config.values["training"]["outer_folds"], 3)
            self.assertEqual(config.path("output_dir"), Path(tmp) / "out")
            with self.assertRaises(KeyError):
                ProjectConfig.load(path, ["training.typo=3"])

    def test_labels_and_metrics(self):
        y = boolean_labels(pd.Series([True, False, "1", "0"]))
        p = np.array([True, True, False, False])
        m = metrics(y, p)
        self.assertEqual((m["TP"], m["FP"], m["FN"], m["TN"]), (1, 1, 1, 1))
        self.assertEqual(m["f1"], 0.5)
        with self.assertRaises(ValueError):
            boolean_labels(pd.Series([None]))

    def test_feature_unknown_radius_and_duplicate_times(self):
        frame = pd.DataFrame(
            {
                "step": [1, 2, 3],
                "timestamp": ["2025-01-01T00:00:00Z"] * 3,
                "eci_nci": [1, 2, 3],
                "network": ["LTE"] * 3,
                "latitude": [48.0, 48.1, 48.0],
                "longitude": [11.0] * 3,
                "outer_radius": [np.nan, 100, 100],
            },
        )
        f = FeatureBuilder().transform(frame)
        self.assertEqual(f.episode.shape, (3, 35))
        self.assertEqual(f.isolation.shape, (3, 8))
        self.assertEqual(f.row_episode.tolist(), [0, 1, 2])
        self.assertTrue(np.isnan(f.episode[0, 3]))
        self.assertTrue((f.episode[:, -8:] == 1).any())

    def test_grouped_thresholds_and_record_partitions(self):
        self.assertEqual(
            ModelTrainer.best_threshold(
                np.array([True, False]), np.array([0.8, 0.2]), [0.5],
            ),
            0.5,
        )
        groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        idx = np.arange(len(groups))
        for a, b in GroupKFold(n_splits=2).split(idx, groups=groups):
            self.assertFalse(set(groups[a]) & set(groups[b]))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            frame = pd.DataFrame(
                {"step": [1, 2, 3], "suspicious": [False, True, False]},
            )
            save_records(
                p, "test", frame, np.array([False, True, False]), "out_of_fold",
            )
            self.assertEqual(pd.read_csv(p / "test_retained.csv").step.tolist(), [1, 3])
            self.assertEqual(pd.read_csv(p / "test_suspicious.csv").step.tolist(), [2])
            self.assertEqual(
                pd.read_csv(p / "test_labeled.csv").input_suspicious.tolist(),
                [False, True, False],
            )


if __name__ == "__main__":
    unittest.main()
