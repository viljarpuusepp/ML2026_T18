"""Focused checks for input parsing, boundaries, rules and grouped predictions."""

import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from build_training_dataset import read_source, truth_values
from prepare_features import compile_v1
from episode_features import episode_features

HERE = Path(__file__).resolve().parent


class TestInputs(unittest.TestCase):
    def test_legacy_csv_and_empty_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Data_track1.csv"
            path.write_text(
                "step;latitude;longitude\n1;48,1;11,2\n;;\n", encoding="utf8"
            )
            frame, skipped = read_source(path)
            self.assertEqual(skipped, 1)
            self.assertAlmostEqual(frame.latitude.iloc[0], 48.1)

    def test_duplicate_step_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "a.csv"
            path.write_text("step,latitude\n1,1\n1,2\n", encoding="utf8")
            with self.assertRaises(ValueError):
                read_source(path)

    def test_labels_strict(self):
        self.assertEqual(truth_values(pd.Series(["True", "0"])).tolist(), [True, False])
        with self.assertRaises(ValueError):
            truth_values(pd.Series(["unknown"]))

    def test_utc_day_boundary(self):
        times = pd.to_datetime(
            ["2026-10-19T23:59:59Z", "2026-10-20T00:00:00Z"], utc=True
        )
        self.assertNotEqual(times[0].floor("D"), times[1].floor("D"))
        self.assertNotEqual(times[0].floor("10s"), times[1].floor("10s"))

    def test_missing_apn_and_flag(self):
        f = pd.DataFrame(
            {
                "cell_updated_flag": [np.nan, np.nan, np.nan, 1],
                "apn_name": [np.nan, "ims", "internet", np.nan],
            }
        )
        keep = f.cell_updated_flag.isna() & f.apn_name.ne("ims")
        self.assertEqual(keep.tolist(), [True, False, True, False])

    def test_radius_overlap_and_missing(self):
        frame = pd.DataFrame(
            {
                "step": [1, 2, 3],
                "eci_nci": [1, 2, 1],
                "network": ["5G"] * 3,
                "latitude": [48.0, 48.0, 48.0],
                "longitude": [11.0, 11.001, 11.0],
                "outer_radius": [100.0, 100.0, np.nan],
                "timestamp": ["2026-01-01T00:00:00Z"] * 2 + ["2026-01-02T00:00:00Z"],
            }
        )
        _, ep = episode_features(frame)
        self.assertEqual(ep.overlap_prev.iloc[1], 1)
        self.assertEqual(ep.log_prev_separation_m.iloc[1], 0)
        self.assertTrue(np.isnan(ep.overlap_next.iloc[1]))
        self.assertEqual(ep.prev_gap_nonpositive.iloc[1], 1)
        self.assertGreater(ep.log_next_gap_s.iloc[1], 10)

    def test_original_v1_transform(self):
        self.assertIsNotNone(compile_v1())

    def test_group_disjoint_and_unique_oof(self):
        p = HERE / "model_run/model_metadata.json"
        if not p.exists():
            self.skipTest("Run model training first")
        meta = json.loads(p.read_text())
        data = np.load(HERE / "prepared/features.npz")
        predictions = np.load(HERE / "model_run/oof_predictions.npz")
        for fold in meta["folds"]:
            self.assertFalse(set(fold["training_groups"]) & set(fold["test_groups"]))
            rows = predictions["fold"] == fold["fold"]
            self.assertEqual(set(data["row_group"][rows]), set(fold["test_groups"]))
        self.assertTrue(np.isin(predictions["fold"], range(1, 6)).all())


if __name__ == "__main__":
    unittest.main()
