"""Tests for labeled-state HMM probabilities, boundaries and pipeline outputs."""

import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trajectory_cleanup.config import ProjectConfig
from trajectory_cleanup.hmm import (
    SupervisedTrajectoryHMM,
    infer_sequence,
    sequence_slices,
)
from trajectory_cleanup.hmm_pipeline import HMMPredictionPipeline, HMMTrainingPipeline


class HMMTests(unittest.TestCase):
    def test_inference_matches_enumerated_state_paths(self):
        initial = np.array([0.7, 0.3])
        transition = np.array([[0.8, 0.2], [0.1, 0.9]])
        likelihood = np.array([[0.8, 0.2], [0.3, 0.7], [0.4, 0.6]])
        posterior, path = infer_sequence(np.log(likelihood), initial, transition)
        states = list(itertools.product((0, 1), repeat=3))
        weights = np.array(
            [
                initial[s[0]]
                * likelihood[0, s[0]]
                * transition[s[0], s[1]]
                * likelihood[1, s[1]]
                * transition[s[1], s[2]]
                * likelihood[2, s[2]]
                for s in states
            ],
        )
        weights /= weights.sum()
        expected = np.array(
            [sum(w for state, w in zip(states, weights) if state[i]) for i in range(3)],
        )
        np.testing.assert_allclose(posterior, expected, rtol=1e-12)
        self.assertEqual(
            path.astype(int).tolist(), list(states[int(np.argmax(weights))]),
        )

    def test_transition_boundaries_and_labels(self):
        labels = np.array([0, 1, 1, 0], bool)
        groups = np.array([0, 0, 1, 1])
        x = np.array([[0.0], [1.0], [1.1], [0.1]])
        model = SupervisedTrajectoryHMM().fit(x, np.arange(4), labels, groups)
        np.testing.assert_array_equal(model.transition_counts_, [[1, 2], [2, 1]])
        np.testing.assert_array_equal(model.initial_counts_, [2, 2])
        with self.assertRaises(ValueError):
            sequence_slices([0, 1, 0])
        with self.assertRaises(ValueError):
            SupervisedTrajectoryHMM().fit(x, np.arange(4), np.ones(4, bool), groups)

    def test_grouped_pipeline_and_unlabeled_prediction(self):
        cfg = json.loads(
            (
                Path(__file__).resolve().parents[1] / "configs/truth_v5_hmm.json"
            ).read_text(encoding="utf-8-sig"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in range(6):
                n = 24
                pd.DataFrame(
                    {
                        "step": range(n),
                        "timestamp": pd.date_range(
                            "2026-01-01", periods=n, freq="s", tz="UTC",
                        ),
                        "eci_nci": [i // 2 for i in range(n)],
                        "network": ["LTE"] * n,
                        "latitude": [50 + group / 10 + i / 1000 for i in range(n)],
                        "longitude": [11.0] * n,
                        "outer_radius": [100] * n,
                        "suspicious": [i % 4 < 2 for i in range(n)],
                    },
                ).to_csv(root / f"sample_{group}_labeled.csv", index=False)
            cfg["paths"].update(
                project_root=str(root),
                input_glob="sample_*_labeled.csv",
                output_dir="train",
                prediction_input="input.csv",
                prediction_output="predict",
            )
            cfg["training"].update(outer_folds=3, inner_folds=2, threads=1)
            config = ProjectConfig(cfg)
            HMMTrainingPipeline(config).run()
            pd.read_csv(root / "sample_0_labeled.csv").drop(
                columns=["suspicious"],
            ).to_csv(root / "input.csv", index=False)
            HMMPredictionPipeline(config).run()
            folds = json.loads((root / "train/folds.json").read_text())
            for fold in folds:
                self.assertFalse(
                    set(fold["training_groups"]) & set(fold["test_groups"]),
                )
            summary = pd.read_csv(root / "train/results/agreement_metrics.csv")
            self.assertEqual(len(summary[summary.fold.eq("all")]), 6)
            for method in ("hmm_posterior", "hmm_viterbi", "gaussian_emission"):
                a = pd.read_csv(
                    root / "train/results/full_fit/sample_0" / f"{method}_labeled.csv",
                )
                b = pd.read_csv(root / "predict" / f"{method}_labeled.csv")
                self.assertTrue(
                    a[["step", "suspicious"]].equals(b[["step", "suspicious"]]),
                )
                rows = pd.concat(
                    [
                        pd.read_csv(p)
                        for p in sorted(
                            (root / "train/results/out_of_fold").glob(
                                f"*/{method}_labeled.csv",
                            ),
                        )
                    ],
                )
                m = summary[
                    (summary.scope == "out_of_fold")
                    & (summary.method == method)
                    & (summary.fold == "all")
                ].iloc[0]
                if method != "hmm_viterbi":
                    self.assertAlmostEqual(
                        m.roc_auc,
                        roc_auc_score(rows.input_suspicious, rows.model_score),
                    )
                    self.assertAlmostEqual(
                        m.average_precision,
                        average_precision_score(
                            rows.input_suspicious, rows.model_score,
                        ),
                    )
                else:
                    self.assertTrue(np.isnan(m.roc_auc))
                for scope in ("out_of_fold", "full_fit"):
                    for folder in (root / "train/results" / scope).iterdir():
                        labeled = pd.read_csv(folder / f"{method}_labeled.csv")
                        kept = pd.read_csv(folder / f"{method}_retained.csv")
                        removed = pd.read_csv(folder / f"{method}_suspicious.csv")
                        self.assertEqual(
                            labeled.loc[~labeled.suspicious, "step"].tolist(),
                            kept.step.tolist(),
                        )
                        self.assertEqual(
                            labeled.loc[labeled.suspicious, "step"].tolist(),
                            removed.step.tolist(),
                        )


if __name__ == "__main__":
    unittest.main()
