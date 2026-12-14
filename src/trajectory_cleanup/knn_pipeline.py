"""KNN-only grouped training and prediction using the shared feature builder."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .feature_builder import FeatureBuilder
from .io import read_source
from .models import ModelTrainer
from .output_paths import available_output_path
from .pipelines import TrainingPipeline, metrics, ranking_metrics, save_records


class KNNTrainingPipeline(TrainingPipeline):
    def run(self):
        output = self.config.path("output_dir")
        frames, starts, x, _iso, row_ep, groups, _eg, y = self.load()
        indices = np.arange(len(y))
        folds = np.zeros(len(y), dtype=int)
        scores = np.full(len(y), np.nan)
        decisions = np.zeros(len(y), dtype=bool)
        details = []

        with threadpool_limits(limits=self.cfg["training"]["threads"]):
            outer = GroupKFold(n_splits=self.cfg["training"]["outer_folds"])

            for number, (train, test) in enumerate(
                outer.split(indices, groups=groups), 1,
            ):
                print(
                    f"Fold {number}: training {len(train):,}, held out {len(test):,}",
                    flush=True,
                )
                threshold = self.trainer.tune(
                    "knn", x, row_ep, y, groups, train)
                estimator = self.trainer.factory.supervised("knn").fit(
                    x[row_ep[train]], y[train],
                )
                scores[test] = self.trainer.predict_scores(
                    estimator, x, row_ep, test)
                decisions[test] = scores[test] >= threshold
                folds[test] = number
                details.append(
                    {
                        "fold": number,
                        "training_groups": np.unique(groups[train]).tolist(),
                        "test_groups": np.unique(groups[test]).tolist(),
                        "threshold": threshold,
                    },
                )

            if not (folds > 0).all() or not np.isfinite(scores).all():
                raise ValueError("Incomplete grouped cross-validation")

            threshold = self.trainer.best_threshold(
                y, scores, self.cfg["models"]["knn"]["thresholds"],
            )

            print(
                f"Full-data model: threshold {threshold:.3f}; fitting and scoring",
                flush=True,
            )

            estimator = self.trainer.factory.supervised(
                "knn").fit(x[row_ep], y)

            full_scores = self.trainer.predict_scores(
                estimator, x, row_ep, indices)

        full = full_scores >= threshold
        output = available_output_path(output)
        output.mkdir(parents=True)

        self.cfg["paths"]["output_dir"] = str(output)

        (output / "models").mkdir()

        joblib.dump(
            {
                "models": {"knn": {"estimator": estimator, "threshold": threshold}},
                "config": self.cfg,
                "feature_names": self.builder.names,
            },
            output / "models/bundle.joblib",
        )

        (output / "config_used.json").write_text(json.dumps(self.cfg, indent=2), encoding="utf-8")
        (output / "folds.json").write_text(json.dumps(details, indent=2), encoding="utf-8")

        reports = []

        for scope, flags, model_scores in (
            ("out_of_fold", decisions, scores),
            ("full_fit", full, full_scores),
        ):
            reports.append(
                dict(
                    scope=scope,
                    method="knn",
                    reference=self.cfg["data"]["label_column"],
                    **metrics(y, flags),
                    **ranking_metrics(y, model_scores),
                ),
            )

            for frame, (trajectory, a, b) in zip(frames, starts):
                dest = output / "results" / scope / trajectory
                dest.mkdir(parents=True)
                exported = frame.copy()
                exported["model_score"] = model_scores[a:b]
                save_records(
                    dest,
                    "knn",
                    exported,
                    flags[a:b],
                    scope,
                    folds[a:b] if scope == "out_of_fold" else None,
                )

        pd.DataFrame(reports).to_csv(output / "results/agreement_metrics.csv", index=False)

        source_paths = sorted(self.config.root.glob(
            self.cfg["paths"]["input_glob"]))

        manifest = []
        for path in source_paths:
            digest_builder = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest_builder.update(chunk)
            digest = digest_builder.hexdigest()
            manifest.append({"source": str(path), "sha256": digest})

        (output / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        print(f"Finished: {output}", flush=True)


class KNNPredictionPipeline:
    def __init__(self, config):
        self.config = config

    def run(self):
        output = self.config.path("prediction_output")
        bundle = joblib.load(self.config.path(
            "output_dir") / "models/bundle.joblib")

        if set(bundle["models"]) != {"knn"}:
            raise ValueError("Expected a KNN-only model bundle")

        frame, _ = read_source(self.config.path("prediction_input"))
        cfg = bundle["config"]

        if cfg["data"]["apply_application_filter"]:
            frame = frame.loc[
                frame.application_name.isin(cfg["data"]["applications"])
            ].reset_index(drop=True)

        features = FeatureBuilder().transform(frame)

        if bundle["feature_names"] != FeatureBuilder.names:
            raise ValueError(
                "Model feature definitions do not match this package")

        model = bundle["models"]["knn"]

        with threadpool_limits(limits=cfg["training"]["threads"]):
            score = ModelTrainer(cfg).predict_scores(
                model["estimator"],
                features.episode,
                features.row_episode,
                np.arange(len(frame)),
            )

        frame["model_score"] = score
        output = available_output_path(output)
        output.mkdir(parents=True)

        save_records(
            output, "knn", frame, score >= model["threshold"], "full_fit_application",
        )

        print(f"Predictions written: {output}", flush=True)
