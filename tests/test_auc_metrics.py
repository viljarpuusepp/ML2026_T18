"""Check held-out ranking scores, undefined cases, and all-model exports."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trajectory_cleanup.config import ProjectConfig
from trajectory_cleanup.pipelines import TrainingPipeline, ranking_metrics


class AucTests(unittest.TestCase):
    def test_ranking_and_undefined(self):
        y = np.array([True, False, True, False])
        scores = np.array([0.9, 0.8, 0.4, 0.1])
        result = ranking_metrics(y, scores)
        self.assertAlmostEqual(result["roc_auc"], 0.75)
        self.assertAlmostEqual(result["average_precision"], 5 / 6)
        self.assertTrue(np.isnan(ranking_metrics(y, None)["roc_auc"]))
        self.assertTrue(
            np.isnan(
                ranking_metrics(np.ones(4, dtype=bool), scores)["average_precision"],
            ),
        )
        with self.assertRaises(ValueError):
            ranking_metrics(y, [0.1, np.nan, 0.2, 0.3])

    def test_all_model_scores_reproduce_metrics(self):
        template = Path(__file__).resolve().parents[1] / "configs/truth_v4_knn.json"
        cfg = json.loads(template.read_text(encoding="utf-8-sig"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in range(4):
                n = 20
                pd.DataFrame(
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
                ).to_csv(root / f"sample_{group}.csv", index=False)
            cfg["paths"].update(
                project_root=str(root), input_glob="sample_*.csv", output_dir="train",
            )
            cfg["data"]["label_column"] = "pattern_label"
            cfg["training"].update(outer_folds=2, inner_folds=2, threads=1)
            cfg["models"]["knn"]["n_neighbors"] = 2
            cfg["models"]["rare_cluster"]["clusters"] = 2
            cfg["models"]["isolation_forest"].update(n_estimators=5, n_jobs=1)
            cfg["models"]["random_forest"].update(n_estimators=4, n_jobs=1)
            cfg["models"]["hist_gradient_boosting"]["max_iter"] = 4
            with patch(
                "trajectory_cleanup.pipelines.baseline_flags",
                side_effect=lambda d, **kwargs: {
                    "truth_v1": np.zeros(len(d), bool),
                    "reachu": np.zeros(len(d), bool),
                },
            ):
                TrainingPipeline(ProjectConfig(cfg)).run()
            table = pd.read_csv(root / "train/results/agreement_metrics.csv")
            for scope in ("out_of_fold", "full_fit"):
                for method in (
                    "knn",
                    "random_forest",
                    "hist_gradient_boosting",
                    "isolation_forest",
                ):
                    rows = pd.concat(
                        [
                            pd.read_csv(p)
                            for p in sorted(
                                (root / "train/results" / scope).glob(
                                    f"*/{method}_labeled.csv",
                                ),
                            )
                        ],
                        ignore_index=True,
                    )
                    metric = table[
                        (table.scope == scope) & (table.method == method)
                    ].iloc[0]
                    self.assertAlmostEqual(
                        metric.roc_auc,
                        roc_auc_score(rows.pattern_label, rows.model_score),
                    )
                    self.assertAlmostEqual(
                        metric.average_precision,
                        average_precision_score(rows.pattern_label, rows.model_score),
                    )
                for method in (
                    "rare_cluster",
                    "either_model",
                    "both_models",
                    "truth_v1",
                    "reachu",
                ):
                    metric = table[
                        (table.scope == scope) & (table.method == method)
                    ].iloc[0]
                    self.assertTrue(np.isnan(metric.roc_auc))
                    self.assertTrue(np.isnan(metric.average_precision))


if __name__ == "__main__":
    unittest.main()
