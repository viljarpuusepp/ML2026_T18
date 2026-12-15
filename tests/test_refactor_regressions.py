"""Regression tests for the refactored labeling and report contracts."""
import sys
import unittest
from pathlib import Path
from string import Template

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from core.dtype_conversions import boolvalues
from core.paths import ARTIFACTS_DIR
from core.validation import require_writable_run
from labeling.trajectory_results_network_accuracy_build import add_radii_features
from model_comparisons.make_summary import TEMPLATES, render


class RefactorRegressionTests(unittest.TestCase):
    def test_nullable_label_contract(self):
        series = pd.Series(["true", None, "0"], index=[2, 4, 7])
        values = boolvalues(series, nullable=True)
        self.assertEqual(values.index.tolist(), [2, 4, 7])
        self.assertEqual(values.isna().tolist(), [False, True, False])
        self.assertEqual(values.fillna(False).to_numpy(dtype=bool).tolist(),
                         [True, False, False])
        with self.assertRaises(ValueError):
            boolvalues(series)
        self.assertEqual(boolvalues(series.dropna()).to_numpy(dtype=bool).tolist(),
                         [True, False])

    def test_v1_default_and_historical_radius(self):
        frame = pd.DataFrame({"network": ["4G", "5G"], "outer_radius": [200, 100]})
        add_radii_features(frame)
        self.assertEqual(frame.effective_outer_radius_m.tolist(), [200, 100])
        add_radii_features(frame, 2.0)
        self.assertEqual(frame.effective_outer_radius_m.tolist(), [400, 100])
        with self.assertRaises(ValueError):
            add_radii_features(frame, 0)

    def test_archive_is_not_a_run_destination(self):
        archive = ARTIFACTS_DIR / "originals"
        for path in (archive, archive / "example" / "results"):
            with self.assertRaisesRegex(ValueError, "Historical artifacts"):
                require_writable_run(path)
        run = ARTIFACTS_DIR / "reruns" / "example"
        self.assertEqual(require_writable_run(run), run)
        with self.assertRaisesRegex(ValueError, "path is required"):
            require_writable_run(None)

    def test_all_summary_templates_available(self):
        for name in ("v2", "v2_runtime", "v3", "v4", "v5"):
            template = Template((TEMPLATES / (name + ".md")).read_text(encoding="utf-8"))
            fields = {match.group("named") or match.group("braced"): "TEST"
                      for match in template.pattern.finditer(template.template)
                      if match.group("named") or match.group("braced")}
            self.assertIn("TEST", render(name, **fields))
