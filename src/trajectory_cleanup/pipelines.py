"""Configurable training and prediction pipelines."""

import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .feature_builder import FeatureBuilder
from .features import compile_v1
from .io import read_source
from .models import ModelTrainer
from .output_paths import available_output_path

METHODS = (
    "rare_cluster",
    "isolation_forest",
    "knn",
    "random_forest",
    "hist_gradient_boosting",
    "either_model",
    "both_models",
    "truth_v1",
    "reachu",
)


def boolean_labels(series):
    value = (
        series.astype("string")
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
    if value.isna().any():
        raise ValueError("Missing or invalid reference labels")
    return value.to_numpy(dtype=bool)


def baseline_flags(data, *, config=None):

    paths = config.values["paths"] if config is not None else {}
    rules_path = config.path("v1_rules") if paths.get("v1_rules") else None
    scratch_dir = config.path("scratch") if paths.get("scratch") else None

    with tempfile.TemporaryDirectory(dir=scratch_dir) as temp:
        path = Path(temp) / "input.csv"
        data.drop(columns=["suspicious"], errors="ignore").to_csv(
            path, index=False)
        scope = {"INPUT_PATH": path, "SCRATCH": Path(temp)}
        exec(compile_v1("v5", rules_path), scope)
        v1 = scope["d"]

    if v1.step.tolist() != data.step.tolist():
        raise ValueError("Truth v1 changed the source record sequence")

    reachu = ~(data.cell_updated_flag.isna() &
               data.apn_name.ne("ims")).to_numpy()

    return {"truth_v1": v1.suspicious.to_numpy(dtype=bool), "reachu": reachu}


def save_records(directory, name, frame, flags, scope, fold=None):
    result = frame.copy()
    if "suspicious" in result:
        result = result.rename(columns={"suspicious": "input_suspicious"})
    if "input_suspicious" in frame and "suspicious" in frame:
        raise ValueError("Input already has input_suspicious")
    result["suspicious"] = flags
    result["prediction_scope"] = scope
    if fold is not None:
        result["evaluation_fold"] = fold
    for suffix, mask in (
        ("labeled", np.ones(len(flags), dtype=bool)),
        ("retained", ~flags),
        ("suspicious", flags),
    ):
        result.loc[mask].to_csv(
            directory / f"{name}_{suffix}.csv", index=False)


def metrics(y, p):
    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    fn = int((y & ~p).sum())
    tn = int((~y & ~p).sum())

    def div(a, b):
        return a / b if b else float("nan")

    return dict(
        records=len(y),
        TP=tp,
        FP=fp,
        FN=fn,
        TN=tn,
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        f1=div(2 * tp, 2 * tp + fp + fn),
        retention=div(tn + fn, len(y)),
    )


def ranking_metrics(y, scores):
    """Evaluate continuous scores; higher means more likely suspicious."""
    if scores is None:
        return {"roc_auc": float("nan"), "average_precision": float("nan")}
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and aligned with labels")
    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan"), "average_precision": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
    }


class TrainingPipeline:
    def __init__(self, config):
        self.config = config
        self.cfg = config.values
        self.builder = FeatureBuilder()
        self.trainer = ModelTrainer(self.cfg)

    def load(self):
        paths = sorted(self.config.root.glob(self.cfg["paths"]["input_glob"]))
        if not paths:
            raise ValueError("No input files match paths.input_glob")
        frames = []
        xs = []
        isos = []
        row_ep = []
        groups = []
        ep_groups = []
        labels = []
        starts = []
        offset = 0
        row_offset = 0

        for index, path in enumerate(paths):
            frame, _ = read_source(path)

            if self.cfg["data"]["apply_application_filter"]:
                frame = frame.loc[
                    frame.application_name.isin(
                        self.cfg["data"]["applications"])
                ].reset_index(drop=True)

            if frame.empty:
                continue
            y = boolean_labels(frame[self.cfg["data"]["label_column"]])
            f = self.builder.transform(frame)
            name = path.stem.removesuffix("_labeled")

            if name in [entry[0] for entry in starts]:
                raise ValueError(f"Duplicate trajectory name: {name}")

            start = row_offset
            row_offset += len(frame)
            starts.append((name, start, row_offset))
            frames.append(frame)
            xs.append(f.episode)
            isos.append(f.isolation)
            row_ep.append(f.row_episode + offset)
            groups.append(np.full(len(frame), index))
            ep_groups.append(np.full(len(f.episode), index))
            labels.append(y)
            offset += len(f.episode)
            print(f"Prepared {name}: {len(frame):,} records", flush=True)

        if not frames:
            raise ValueError("No records remain after filtering")

        return (
            frames,
            starts,
            np.concatenate(xs),
            np.concatenate(isos),
            np.concatenate(row_ep),
            np.concatenate(groups),
            np.concatenate(ep_groups),
            np.concatenate(labels),
        )

    def run(self):
        output = self.config.path("output_dir")
        frames, starts, x, iso, row_ep, groups, ep_groups, y = self.load()
        n = len(y)
        indices = np.arange(n)
        fold = np.zeros(n, dtype=int)
        flags = {name: np.zeros(n, dtype=bool) for name in METHODS}
        scores = {name: np.full(n, np.nan)
                  for name in self.trainer.supervised_names}
        scores["isolation_forest"] = np.full(n, np.nan)

        for frame, (_, a, b) in zip(frames, starts):
            for name, values in baseline_flags(frame, config=self.config).items():
                flags[name][a:b] = values

        fold_metadata = []

        with threadpool_limits(limits=self.cfg["training"]["threads"]):
            splitter = GroupKFold(n_splits=self.cfg["training"]["outer_folds"])

            for i, (train, test) in enumerate(splitter.split(indices, groups=groups), 1):
                print(
                    f"Fold {i}: {len(train):,} training, "
                    f"{len(test):,} held-out records",
                    flush=True,
                )

                details = {
                    "fold": i,
                    "training_groups": np.unique(groups[train]).tolist(),
                    "test_groups": np.unique(groups[test]).tolist(),
                    "thresholds": {},
                }

                for name in self.trainer.supervised_names:
                    threshold = self.trainer.tune(
                        name, x, row_ep, y, groups, train)
                    details["thresholds"][name] = threshold
                    model = self.trainer.factory.supervised(name).fit(
                        x[row_ep[train]], y[train],
                    )
                    scores[name][test] = self.trainer.predict_scores(
                        model, x, row_ep, test,
                    )
                    flags[name][test] = scores[name][test] >= threshold

                train_ep = np.flatnonzero(
                    np.isin(ep_groups, np.unique(groups[train])))

                unsup = self.trainer.fit_unsupervised(x, iso, train_ep)

                flags["rare_cluster"][test], flags["isolation_forest"][test] = (
                    self.trainer.unsupervised(unsup, x, iso, row_ep, test)
                )
                scores["isolation_forest"][test] = self.trainer.isolation_scores(unsup, iso, row_ep, test)
                fold[test] = i
                fold_metadata.append(details)

            if not (fold > 0).all() or not all(np.isfinite(s).all() for s in scores.values()):
                raise ValueError("Incomplete out-of-fold predictions")

            flags["either_model"] = (flags["random_forest"] | flags["hist_gradient_boosting"])

            flags["both_models"] = (flags["random_forest"] & flags["hist_gradient_boosting"])

            bundles = {}
            full_scores = {}
            full = {"truth_v1": flags["truth_v1"], "reachu": flags["reachu"]}

            for name in self.trainer.supervised_names:
                candidates = (
                    self.cfg["models"]["knn"]["thresholds"]
                    if name == "knn"
                    else self.cfg["models"]["tree_thresholds"]
                )
                threshold = self.trainer.best_threshold(
                    y, scores[name], candidates)
                model = self.trainer.factory.supervised(name).fit(x[row_ep], y)
                bundles[name] = {"estimator": model, "threshold": threshold}
                full_scores[name] = self.trainer.predict_scores(
                    model, x, row_ep, indices,
                )
                full[name] = full_scores[name] >= threshold

            bundles["unsupervised"] = self.trainer.fit_unsupervised(x, iso, np.arange(len(x)))

            full["rare_cluster"], full["isolation_forest"] = self.trainer.unsupervised(bundles["unsupervised"], x, iso, row_ep, indices)

            full_scores["isolation_forest"] = self.trainer.isolation_scores(bundles["unsupervised"], iso, row_ep, indices)

            full["either_model"] = (full["random_forest"] | full["hist_gradient_boosting"])
            full["both_models"] = full["random_forest"] & full["hist_gradient_boosting"]

        output = available_output_path(output)
        output.mkdir(parents=True)
        self.cfg["paths"]["output_dir"] = str(output)
        (output / "models").mkdir()

        joblib.dump(
            {
                "models": bundles,
                "config": self.cfg,
                "feature_names": self.builder.names,
            },
            output / "models/bundle.joblib",
        )
        (output / "config_used.json").write_text(json.dumps(self.cfg, indent=2), encoding="utf-8")
        (output / "folds.json").write_text(json.dumps(fold_metadata, indent=2), encoding="utf-8")

        reports = []

        for scope, decision, scope_scores in (
            ("out_of_fold", flags, scores),
            ("full_fit", full, full_scores),
        ):
            for name in METHODS:
                reports.append(
                    dict(
                        scope=scope,
                        method=name,
                        reference=self.cfg["data"]["label_column"],
                        **metrics(y, decision[name]),
                        **ranking_metrics(y, scope_scores.get(name)),
                    ),
                )

            for frame, (trajectory, a, b) in zip(frames, starts):
                dest = output / "results" / scope / trajectory
                dest.mkdir(parents=True)
                for name in METHODS:
                    exported = frame.copy()
                    if name in scope_scores:
                        exported["model_score"] = scope_scores[name][a:b]
                    save_records(
                        dest,
                        name,
                        exported,
                        decision[name][a:b],
                        scope,
                        fold[a:b] if scope == "out_of_fold" else None,
                    )
                if scope == "out_of_fold":
                    comparison = frame[
                        ["step", "timestamp", "latitude", "longitude"]
                    ].copy()
                    for name in (
                        "rare_cluster",
                        "isolation_forest",
                        "knn",
                        "truth_v1",
                        "reachu",
                    ):
                        comparison["oof_" + name +
                                   "_suspicious"] = flags[name][a:b]
                        comparison["full_" + name +
                                   "_suspicious"] = full[name][a:b]
                    cdir = output / "results/comparison"
                    cdir.mkdir(exist_ok=True)
                    comparison.to_csv(cdir / f"{trajectory}_comparison.csv", index=False)

        pd.DataFrame(reports).to_csv(output / "results/agreement_metrics.csv", index=False)

        print(f"Finished: {output}", flush=True)


class PredictionPipeline:
    def __init__(self, config):
        self.config = config

    def run(self):
        output = self.config.path("prediction_output")
        bundle = joblib.load(self.config.path(
            "output_dir") / "models/bundle.joblib")
        data, _ = read_source(self.config.path("prediction_input"))
        cfg = bundle["config"]

        if cfg["data"]["apply_application_filter"]:
            data = data.loc[
                data.application_name.isin(cfg["data"]["applications"])
            ].reset_index(drop=True)

        f = FeatureBuilder().transform(data)

        if bundle["feature_names"] != FeatureBuilder.names:
            raise ValueError(
                "Model feature definitions do not match this package")

        trainer = ModelTrainer(cfg)
        models = bundle["models"]
        ids = np.arange(len(data))
        result = baseline_flags(data, config=self.config)

        with threadpool_limits(limits=cfg["training"]["threads"]):
            for name in trainer.supervised_names:
                model = models[name]
                result[name] = (
                    trainer.predict_scores(
                        model["estimator"], f.episode, f.row_episode, ids,
                    )
                    >= model["threshold"]
                )

            result["rare_cluster"], result["isolation_forest"] = trainer.unsupervised(
                models["unsupervised"], f.episode, f.isolation, f.row_episode, ids,
            )

        result["either_model"] = (result["random_forest"] | result["hist_gradient_boosting"])
        result["both_models"] = (result["random_forest"] & result["hist_gradient_boosting"])

        output = available_output_path(output)
        output.mkdir(parents=True)

        for name in METHODS:
            save_records(output, name, data,
                         result[name], "full_fit_application")

        print(f"Predictions written: {output}", flush=True)
