"""Grouped v5 HMM experiment and reusable offline prediction."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .feature_builder import FeatureBuilder
from .hmm import SupervisedTrajectoryHMM
from .io import read_source
from .models import ModelTrainer
from .output_paths import available_output_path
from .pipelines import TrainingPipeline, metrics, ranking_metrics, save_records

METHODS = ("hmm_posterior", "hmm_viterbi", "gaussian_emission")


class HMMTrainingPipeline(TrainingPipeline):
    def new_model(self):
        h = self.cfg["hmm"]
        return SupervisedTrajectoryHMM(
            h["transition_pseudocount"], h["variance_smoothing"],
        )

    def tune(self, x, row_ep, y, groups, train):
        scores = np.full(len(train), np.nan)
        baseline = np.full(len(train), np.nan)
        splitter = GroupKFold(n_splits=self.cfg["training"]["inner_folds"])
        for fit, validation in splitter.split(train, groups=groups[train]):
            a, b = train[fit], train[validation]
            if set(groups[a]) & set(groups[b]):
                raise AssertionError("Inner group leakage")
            model = self.new_model().fit(x, row_ep[a], y[a], groups[a])
            scores[validation], _, baseline[validation] = model.predict(
                x, row_ep[b], groups[b],
            )
        if not np.isfinite(scores).all() or not np.isfinite(baseline).all():
            raise ValueError("Incomplete inner-fold scores")
        candidates = self.cfg["hmm"]["thresholds"]
        return (
            ModelTrainer.best_threshold(y[train], scores, candidates),
            ModelTrainer.best_threshold(y[train], baseline, candidates),
        )

    def run(self):
        frames, bounds, x, _iso, row_ep, groups, _ep_groups, y = self.load()
        n = len(y)
        rows = np.arange(n)
        folds = np.zeros(n, dtype=int)
        scores = {
            "hmm_posterior": np.full(n, np.nan),
            "gaussian_emission": np.full(n, np.nan),
        }
        flags = {key: np.zeros(n, dtype=bool) for key in METHODS}
        metadata = []
        with threadpool_limits(limits=self.cfg["training"]["threads"]):
            splitter = GroupKFold(n_splits=self.cfg["training"]["outer_folds"])
            for i, (train, test) in enumerate(splitter.split(rows, groups=groups), 1):
                print(
                    f"Fold {i}: {len(train):,} train, {len(test):,} held-out records",
                    flush=True,
                )
                if set(groups[train]) & set(groups[test]):
                    raise AssertionError("Outer group leakage")
                threshold, base_threshold = self.tune(
                    x, row_ep, y, groups, train)
                model = self.new_model().fit(
                    x, row_ep[train], y[train], groups[train])
                posterior, viterbi, baseline = model.predict(
                    x, row_ep[test], groups[test],
                )
                scores["hmm_posterior"][test] = posterior
                scores["gaussian_emission"][test] = baseline
                flags["hmm_posterior"][test] = posterior >= threshold
                flags["hmm_viterbi"][test] = viterbi
                flags["gaussian_emission"][test] = baseline >= base_threshold
                folds[test] = i
                metadata.append(
                    {
                        "fold": i,
                        "training_groups": np.unique(groups[train]).tolist(),
                        "test_groups": np.unique(groups[test]).tolist(),
                        "hmm_threshold": threshold,
                        "baseline_threshold": base_threshold,
                        "initial_counts_smoothed": model.initial_counts_.tolist(),
                        "transition_counts_smoothed": model.transition_counts_.tolist(),
                        "transition_probabilities": model.transition_.tolist(),
                    },
                )
                print(
                    f"  thresholds HMM={threshold:.3f}, emissions={base_threshold:.3f}",
                    flush=True,
                )
            if not (folds > 0).all() or any(
                not np.isfinite(v).all() for v in scores.values()
            ):
                raise ValueError("Incomplete out-of-fold predictions")
            hmm_threshold = ModelTrainer.best_threshold(
                y, scores["hmm_posterior"], self.cfg["hmm"]["thresholds"],
            )
            baseline_threshold = ModelTrainer.best_threshold(
                y, scores["gaussian_emission"], self.cfg["hmm"]["thresholds"],
            )
            print("Fitting full-data HMM", flush=True)
            final_model = self.new_model().fit(x, row_ep, y, groups)
            post, vpath, base = final_model.predict(x, row_ep, groups)
        full_scores = {"hmm_posterior": post, "gaussian_emission": base}
        full_flags = {
            "hmm_posterior": post >= hmm_threshold,
            "hmm_viterbi": vpath,
            "gaussian_emission": base >= baseline_threshold,
        }
        output = available_output_path(self.config.path("output_dir"))
        output.mkdir(parents=True)
        self.cfg["paths"]["output_dir"] = str(output)
        (output / "models").mkdir()
        joblib.dump(
            {
                "model": final_model,
                "hmm_threshold": hmm_threshold,
                "baseline_threshold": baseline_threshold,
                "feature_names": self.builder.names,
                "config": self.cfg,
            },
            output / "models/hmm.joblib",
        )
        (output / "config_used.json").write_text(
            json.dumps(self.cfg, indent=2), encoding="utf-8",
        )
        (output / "folds.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8",
        )
        (output / "model_parameters.json").write_text(
            json.dumps(
                {
                    "initial_probabilities": final_model.initial_.tolist(),
                    "transition_probabilities": final_model.transition_.tolist(),
                    "initial_counts_smoothed": final_model.initial_counts_.tolist(),
                    "transition_counts_smoothed": (
                        final_model.transition_counts_.tolist()
                    ),
                    "hmm_threshold": hmm_threshold,
                    "baseline_threshold": baseline_threshold,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        report = []
        per_trajectory = []
        coverage = []
        for scope, decisions, scope_scores in (
            ("out_of_fold", flags, scores),
            ("full_fit", full_flags, full_scores),
        ):
            for name in METHODS:
                score = scope_scores.get(name)
                report.append(
                    dict(
                        scope=scope,
                        method=name,
                        fold="all",
                        **metrics(y, decisions[name]),
                        **ranking_metrics(y, score),
                    ),
                )
                if scope == "out_of_fold":
                    for i in range(1, self.cfg["training"]["outer_folds"] + 1):
                        mask = folds == i
                        report.append(
                            dict(
                                scope=scope,
                                method=name,
                                fold=i,
                                **metrics(y[mask], decisions[name][mask]),
                                **ranking_metrics(
                                    y[mask], score[mask] if score is not None else None,
                                ),
                            ),
                        )
            for frame, (trajectory, a, b) in zip(frames, bounds):
                dest = output / "results" / scope / trajectory
                dest.mkdir(parents=True)
                time = pd.to_datetime(
                    frame.timestamp, format="mixed", utc=True, errors="coerce",
                )
                bins = time.dt.floor("10s")
                timing = (time.diff().dt.total_seconds() <= 0) | time.isna()
                for name in METHODS:
                    score = scope_scores.get(name)
                    v = decisions[name][a:b]
                    part = frame.copy()
                    if score is not None:
                        part["model_score"] = score[a:b]
                    save_records(
                        dest,
                        name,
                        part,
                        v,
                        scope,
                        folds[a:b] if scope == "out_of_fold" else None,
                    )
                    per_trajectory.append(
                        dict(
                            scope=scope,
                            trajectory=trajectory,
                            method=name,
                            **metrics(y[a:b], v),
                            **ranking_metrics(
                                y[a:b], score[a:b] if score is not None else None,
                            ),
                        ),
                    )
                    allbins = set(bins.dropna())
                    kept = set(bins[~v].dropna())
                    bad = set(bins[timing].dropna())
                    coverage.append(
                        dict(
                            scope=scope,
                            trajectory=trajectory,
                            method=name,
                            observed_10s_intervals=len(allbins),
                            intervals_without_retained=len(allbins - kept),
                            intervals_with_nonpositive_gap=len(bad),
                            lost_intervals_with_nonpositive_gap=len(
                                (allbins - kept) & bad,
                            ),
                            invalid_timestamps=int(time.isna().sum()),
                        ),
                    )
                print(f"Exported {scope}: {trajectory}", flush=True)
        pd.DataFrame(report).to_csv(
            output / "results/agreement_metrics.csv", index=False,
        )
        pd.DataFrame(per_trajectory).to_csv(
            output / "results/metrics_by_trajectory.csv", index=False,
        )
        pd.DataFrame(coverage).to_csv(
            output / "results/coverage_10_seconds.csv", index=False,
        )
        paths = sorted(self.config.root.glob(self.cfg["paths"]["input_glob"]))
        manifest = []
        for p in paths:
            digest = hashlib.sha256()
            with p.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            manifest.append(
                {
                    "trajectory": p.stem.removesuffix("_labeled"),
                    "sha256": digest.hexdigest(),
                },
            )
        (output / "source_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8",
        )
        print(f"Finished: {output}", flush=True)


class HMMPredictionPipeline:
    def __init__(self, config):
        self.config = config

    def run(self):
        bundle = joblib.load(self.config.path(
            "output_dir") / "models/hmm.joblib")
        data, _ = read_source(self.config.path("prediction_input"))
        cfg = bundle["config"]

        if cfg["data"]["apply_application_filter"]:
            data = data.loc[
                data.application_name.isin(cfg["data"]["applications"])
            ].reset_index(drop=True)

        if data.empty:
            raise ValueError("No rows after filtering")
        features = FeatureBuilder().transform(data)
        if bundle["feature_names"] != FeatureBuilder.names:
            raise ValueError("Feature definitions differ from model bundle")
        with threadpool_limits(limits=cfg["training"]["threads"]):
            posterior, path, baseline = bundle["model"].predict(
                features.episode, features.row_episode, np.zeros(
                    len(data), dtype=int),
            )
        decisions = {
            "hmm_posterior": posterior >= bundle["hmm_threshold"],
            "hmm_viterbi": path,
            "gaussian_emission": baseline >= bundle["baseline_threshold"],
        }
        scores = {"hmm_posterior": posterior, "gaussian_emission": baseline}
        output = available_output_path(self.config.path("prediction_output"))
        output.mkdir(parents=True)
        for name in METHODS:
            frame = data.copy()
            if name in scores:
                frame["model_score"] = scores[name]
            save_records(output, name, frame,
                         decisions[name], "full_fit_application")
        print(f"Predictions written: {output}", flush=True)
