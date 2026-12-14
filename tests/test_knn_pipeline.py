"""Exercise KNN-only training and reusable prediction on small trajectories."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trajectory_cleanup.config import ProjectConfig
from trajectory_cleanup.knn_pipeline import KNNPredictionPipeline, KNNTrainingPipeline


class KNNFlowTest(unittest.TestCase):
    def test_train_and_predict(self):
        template = Path(__file__).resolve().parents[1] / "configs/truth_v4_knn.json"
        cfg = json.loads(template.read_text(encoding="utf-8-sig"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in range(4):
                n = 20
                frame = pd.DataFrame(
                    {
                        "step": range(n),
                        "timestamp": pd.date_range(
                            "2026-01-01", periods=n, freq="s", tz="UTC",
                        ),
                        "eci_nci": [i % 3 for i in range(n)],
                        "network": ["LTE"] * n,
                        "latitude": [50 + group / 10 + i / 1000 for i in range(n)],
                        "longitude": [11.0] * n,
                        "outer_radius": [100] * n,
                        "pattern_label": [i % 2 for i in range(n)],
                    },
                )
                frame.to_csv(root / f"sample_{group}.csv", index=False)
            cfg["data"]["label_column"] = "pattern_label"
            cfg["paths"].update(
                project_root=str(root),
                input_glob="sample_*.csv",
                output_dir="train",
                prediction_input="sample_0.csv",
                prediction_output="predict",
            )
            cfg["training"].update(outer_folds=2, inner_folds=2, threads=1)
            cfg["models"]["knn"]["n_neighbors"] = 2
            config = ProjectConfig(cfg)
            KNNTrainingPipeline(config).run()
            KNNPredictionPipeline(config).run()
            original = (root / "predict/knn_labeled.csv").read_bytes()
            KNNPredictionPipeline(config).run()
            self.assertEqual((root / "predict/knn_labeled.csv").read_bytes(), original)
            prediction_copies = list(root.glob("predict_*"))
            self.assertEqual(len(prediction_copies), 1)
            self.assertTrue((prediction_copies[0] / "knn_labeled.csv").is_file())
            KNNTrainingPipeline(config).run()
            runs = list(root.glob("train_*"))
            self.assertEqual(len(runs), 1)
            self.assertEqual(Path(config.values["paths"]["output_dir"]), runs[0])
            self.assertEqual(
                Path(
                    json.loads((runs[0] / "config_used.json").read_text())["paths"][
                        "output_dir"
                    ],
                ),
                runs[0],
            )
            train = pd.read_csv(
                root / "train/results/full_fit/sample_0/knn_labeled.csv",
            )
            pred = pd.read_csv(root / "predict/knn_labeled.csv")
            self.assertTrue(
                train[["step", "suspicious"]].equals(pred[["step", "suspicious"]]),
            )
            self.assertEqual(
                {p.name for p in (root / "predict").glob("*.csv")},
                {"knn_labeled.csv", "knn_retained.csv", "knn_suspicious.csv"},
            )
            for scope in ("out_of_fold", "full_fit"):
                rows = pd.concat(
                    [
                        pd.read_csv(p)
                        for p in sorted(
                            (root / "train/results" / scope).glob("*/knn_labeled.csv"),
                        )
                    ],
                    ignore_index=True,
                )
                metric = pd.read_csv(root / "train/results/agreement_metrics.csv")
                metric = metric[metric.scope.eq(scope)].iloc[0]
                self.assertAlmostEqual(
                    metric.roc_auc, roc_auc_score(rows.pattern_label, rows.model_score),
                )
                self.assertAlmostEqual(
                    metric.average_precision,
                    average_precision_score(rows.pattern_label, rows.model_score),
                )
            folds = json.loads((root / "train/folds.json").read_text())
            for fold in folds:
                self.assertFalse(
                    set(fold["training_groups"]) & set(fold["test_groups"]),
                )
            self.assertEqual(
                len(
                    pd.read_csv(
                        root / "train/results/out_of_fold/sample_0/knn_labeled.csv",
                    ),
                ),
                20,
            )


if __name__ == "__main__":
    unittest.main()
