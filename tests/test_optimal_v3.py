"""Small checks for the selected Truth v3 comparison."""
import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_comparisons.optimal_v3 import metrics, predict, reuse_hgb, save_method
from model_comparisons.plot_optimal_v3_roc import METHODS, main as plot_roc


class TestOptimalV3(unittest.TestCase):
    def test_interrupted_checkpoint_does_not_mark_method_complete(self):
        def interrupted_write(target, **arrays):
            if hasattr(target, "write"):
                target.write(b"partial archive")
            else:
                Path(target).write_bytes(b"partial archive")
            raise OSError("interrupted")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_run").mkdir()
            with patch.object(np, "savez_compressed", interrupted_write):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    save_method(root, "knn", oof=np.array([True]))
            checkpoint = root / "model_run/knn_predictions.npz"
            self.assertFalse(checkpoint.exists())
            save_method(root, "knn", oof=np.array([True]))
            with np.load(checkpoint) as saved:
                np.testing.assert_array_equal(saved["oof"], [True])

    def test_hgb_reuse_rejects_a_different_seed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "metadata.json").write_text(json.dumps({
                "feature_names": ["x"], "config": {"models": {}, "training": {"seed": 1}},
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "configuration"):
                reuse_hgb(root, root, {"features": ["x"]}, None,
                          {"models": {}, "training": {"seed": 2}})

    def test_query_deduplication_preserves_first_record_feature(self):
        class Model:
            classes_ = [False, True]

            def predict_proba(self, x):
                scores = np.where(x[:, -1] == 1, .8, .1)
                return np.column_stack([1 - scores, scores])

        data = {
            "x": np.array([[2, 1], [2, 0], [2, 0], [3, 1], [3, 0]]),
            "row_ep": np.array([0, 0, 0, 1, 1]),
            "first": np.array([True, False, False, True, False]),
        }
        rows = np.array([4, 0, 2, 3, 1])
        np.testing.assert_allclose(predict(Model(), data, rows, 2),
                                   [.1, .8, .1, .8, .1])

    def test_binary_metrics_have_no_auc(self):
        result = metrics(np.array([True, True, False, False]),
                         np.array([True, False, True, False]))
        self.assertEqual([result[k] for k in ("TP", "FP", "FN", "TN")], [1, 1, 1, 1])
        self.assertEqual(result["f1"], .5)
        self.assertTrue(np.isnan(result["roc_auc"]))

    def test_roc_has_only_the_all_labels_panel(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "prepared").mkdir()
            (root / "model_run").mkdir()
            step = np.arange(4)
            truth = np.array([True, False, True, False])
            np.savez(root / "prepared/data.npz", row_step=step, truth=truth,
                     manual=[True, True, False, False])
            np.savez(root / "model_run/out_of_fold_predictions.npz", step=step,
                     fold=np.ones(4), knn_score=[.9, .8, .7, .1],
                     **{method: truth for method, *_ in METHODS})
            output = root / "roc.svg"
            args = ["plot_optimal_v3_roc", "--root", tmp, "--original-run", tmp,
                    "--output", str(output)]
            with patch.object(sys, "argv", args), matplotlib.rc_context({"svg.fonttype": "none"}):
                plot_roc()
            labels = [node.text for node in ET.parse(output).iter("{http://www.w3.org/2000/svg}text")]
            self.assertEqual(labels.count("False positive rate"), 1)
            self.assertIn("All v3 reference labels (4 records)", labels)
            self.assertIn("KNN (AUC 0.750)", labels)
            self.assertIn("RF or HGB (OR)", labels)
            self.assertIn("RF and HGB (AND)", labels)
            self.assertIn("Isolation Forest is a standalone baseline, not part of either ensemble.", labels)


if __name__ == "__main__":
    unittest.main()
