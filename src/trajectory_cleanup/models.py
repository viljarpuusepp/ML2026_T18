"""Train and apply estimators with trajectory-grouped validation."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


class ModelFactory:
    def __init__(self, config):
        self.cfg = config
        self.seed = config["training"]["seed"]

    @staticmethod
    def imputer():
        return SimpleImputer(
            strategy="median", add_indicator=True, keep_empty_features=True,
        )

    def supervised(self, name):
        params = dict(self.cfg["models"][name])

        if name == "knn":
            params.pop("thresholds")
            return Pipeline(
                [
                    ("impute", self.imputer()),
                    ("scale", RobustScaler()),
                    ("model", KNeighborsClassifier(**params)),
                ],
            )

        params["random_state"] = self.seed

        cls = (
            RandomForestClassifier
            if name == "random_forest"
            else HistGradientBoostingClassifier
        )

        return Pipeline([("impute", self.imputer()), ("model", cls(**params))])

    def rare(self):
        p = self.cfg["models"]["rare_cluster"]
        return Pipeline(
            [
                ("impute", self.imputer()),
                ("scale", RobustScaler()),
                (
                    "model",
                    KMeans(
                        n_clusters=p["clusters"],
                        n_init=p["n_init"],
                        random_state=self.seed,
                    ),
                ),
            ],
        )

    def isolation(self):
        p = self.cfg["models"]["isolation_forest"]
        return Pipeline(
            [
                ("impute", self.imputer()),
                (
                    "model",
                    IsolationForest(
                        n_estimators=p["n_estimators"],
                        n_jobs=p["n_jobs"],
                        random_state=self.seed,
                    ),
                ),
            ],
        )


class ModelTrainer:
    supervised_names = ("knn", "random_forest", "hist_gradient_boosting")

    def __init__(self, config):
        self.cfg = config
        self.factory = ModelFactory(config)

    @staticmethod
    def best_threshold(y, scores, candidates):
        ranked = []

        for t in candidates:
            p = scores >= t
            tp = int((p & y).sum())
            fp = int((p & ~y).sum())
            fn = int((~p & y).sum())
            den = 2 * tp + fp + fn
            ranked.append((2 * tp / den if den else 0, float(t)))

        return max(ranked)[1]

    def predict_scores(self, model, x, row_ep, rows):
        episodes, reverse = np.unique(row_ep[rows], return_inverse=True)
        out = np.empty(len(episodes))
        batch = self.cfg["training"]["batch_size"]

        for start in range(0, len(episodes), batch):
            out[start: start + batch] = model.predict_proba(
                x[episodes[start: start + batch]],
            )[:, list(model.classes_).index(True)]

        return out[reverse]

    def tune(self, name, x, row_ep, y, groups, train):
        scores = np.full(len(train), np.nan)
        folds = self.cfg["training"]["inner_folds"]

        for fit, val in GroupKFold(n_splits=folds).split(train, groups=groups[train]):
            model = self.factory.supervised(name)
            model.fit(x[row_ep[train[fit]]], y[train[fit]])
            scores[val] = self.predict_scores(model, x, row_ep, train[val])

        if not np.isfinite(scores).all():
            raise ValueError("Inner folds did not score every training record")

        candidates = (
            self.cfg["models"]["knn"]["thresholds"]
            if name == "knn"
            else self.cfg["models"]["tree_thresholds"]
        )

        return self.best_threshold(y[train], scores, candidates)

    def fit_unsupervised(self, x, iso, train_ep):
        rare = self.factory.rare().fit(x[train_ep])
        labels = rare.named_steps["model"].labels_

        sizes = np.bincount(
            labels, minlength=self.cfg["models"]["rare_cluster"]["clusters"],
        )

        ids = np.flatnonzero(
            sizes / len(train_ep)
            <= self.cfg["models"]["rare_cluster"]["max_cluster_fraction"],
        )
        isolation = self.factory.isolation().fit(iso[train_ep])

        cutoff = float(
            np.quantile(
                -isolation.score_samples(iso[train_ep]),
                self.cfg["models"]["isolation_forest"]["score_quantile"],
            ),
        )

        return {
            "rare": rare,
            "rare_ids": ids,
            "isolation": isolation,
            "isolation_cutoff": cutoff,
        }

    @staticmethod
    def unsupervised(bundle, x, iso, row_ep, rows):
        eps, inverse = np.unique(row_ep[rows], return_inverse=True)
        cluster = bundle["rare"].predict(x[eps])
        score = -bundle["isolation"].score_samples(iso[eps])

        return np.isin(cluster, bundle["rare_ids"])[inverse], (
            score >= bundle["isolation_cutoff"]
        )[inverse]

    @staticmethod
    def isolation_scores(bundle, iso, row_ep, rows):
        """Return larger anomaly scores for more isolated episodes."""
        eps, inverse = np.unique(row_ep[rows], return_inverse=True)

        return (-bundle["isolation"].score_samples(iso[eps]))[inverse]
