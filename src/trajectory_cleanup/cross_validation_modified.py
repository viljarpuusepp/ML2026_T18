"""Forward cross-validation of supervised models using rare-cluster features.

This is an offline experiment: features use previous and future episodes within
separate train and test blocks, but never cross the split boundary. Labels are
v2 record-level decisions, not independently verified physical locations.
"""

import argparse
import hashlib
import json
import warnings
from os.path import relpath
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, RobustScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

from core.config import configured_path, load_config
from core.paths import PROJECT_ROOT
from core.validation import validate_paths

from .episode_features import FEATURES
from .episode_features import legacy_episode_features as episode_features


def validate_data(df, required):

    if required - set(df.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(df.columns))}")

    if (
        not df.step.is_unique
        or df.step.isna().any()
        or df.suspicious.isna().any()
        or not pd.api.types.is_bool_dtype(df.suspicious)
    ):
        raise ValueError("Unique steps and complete boolean labels required")

def matrix(rows):
    raw, ep = episode_features(rows)
    merged = raw[["step", "episode_id"]].merge(
        ep[["episode_id"] + FEATURES],
        on="episode_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if merged.step.tolist() != rows.step.tolist():
        raise ValueError("Feature merge changed record order")
    return merged[FEATURES]


def models():
    def prep():
        return [
            (
                "impute",
                SimpleImputer(
                    strategy="median", add_indicator=True, keep_empty_features=True,
                ),
            ),
            ("scale", RobustScaler()),
        ]

    return {
        "random_forest": Pipeline(
            prep()
            + [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ],
        ),
        "knn": Pipeline(
            prep()
            + [
                (
                    "model",
                    KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1),
                ),
            ],
        ),
        "episode_tree": Pipeline(
            prep()
            + [
                (
                    "model",
                    DecisionTreeClassifier(
                        max_depth=2, class_weight="balanced", random_state=42,
                    ),
                ),
            ],
        ),
    }


def bayes_score(train, test, y):
    imputer = SimpleImputer(
        strategy="median", add_indicator=True, keep_empty_features=True,
    )
    a = imputer.fit_transform(train)
    b = imputer.transform(test)
    bins = KBinsDiscretizer(
        n_bins=5,
        encode="ordinal",
        strategy="quantile",
        subsample=None,
        quantile_method="averaged_inverted_cdf",
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Feature .* is constant")
        warnings.filterwarnings("ignore", message="Bins whose width.*")
        a = bins.fit_transform(a).astype(int)
        b = bins.transform(b).astype(int)
    model = CategoricalNB(alpha=1.0, min_categories=np.maximum(bins.n_bins_, 1))
    model.fit(a, y)
    return model.predict_proba(b)[:, list(model.classes_).index(True)]


def metrics(y, pred):
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[False, True]).ravel())
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "accuracy": (tp + tn) / len(y),
    }

def run_cross_validation(input_path: Path, output_dir: Path, *, pbar=None) -> None:

    d = pd.read_csv(input_path, low_memory=False)

    needed = {
        "step",
        "timestamp",
        "eci_nci",
        "network",
        "latitude",
        "longitude",
        "outer_radius",
        "suspicious",
    }

    validate_data(d, needed)

    episode = (
        d.eci_nci.ne(d.eci_nci.shift())
        | d.network.ne(d.network.shift())
        | d.latitude.ne(d.latitude.shift())
        | d.longitude.ne(d.longitude.shift())
    ).cumsum()

    ids = episode.drop_duplicates().to_numpy()

    if pbar is not None:
        pbar.update(1)

    summaries = []
    predictions = []

    for fold, (tr_ep, te_ep) in enumerate(TimeSeriesSplit(n_splits=5).split(ids), 1):
        tr = np.flatnonzero(episode.isin(ids[tr_ep]).to_numpy())
        te = np.flatnonzero(episode.isin(ids[te_ep]).to_numpy())

        assert tr[-1] < te[0] and not set(episode.iloc[tr]) & set(episode.iloc[te])

        Xtr = matrix(d.iloc[tr])
        Xte = matrix(d.iloc[te])
        ytr, yte = d.suspicious.iloc[tr], d.suspicious.iloc[te]

        if ytr.nunique() != 2:
            raise ValueError(f"Fold {fold} needs both classes in training")

        block = (
            d.iloc[te][["step", "timestamp", "suspicious"]]
            .rename(columns={"suspicious": "truth_v2_suspicious"})
            .copy()
        )
        block.insert(0, "fold", fold)

        scores = {}

        for name, model in models().items():
            model.fit(Xtr, ytr)
            scores[name] = model.predict_proba(Xte)[:, list(model.classes_).index(True)]

        scores["categorical_naive_bayes"] = bayes_score(Xtr, Xte, ytr)

        for name, score in scores.items():
            pred = score >= 0.5
            block[name + "_score"] = score
            block[name + "_suspicious"] = pred
            summaries.append(
                {
                    "fold": fold,
                    "model": name,
                    "train_rows": len(tr),
                    "train_suspicious": int(ytr.sum()),
                    "test_rows": len(te),
                    "test_suspicious": int(yte.sum()),
                    "test_first_step": int(d.step.iloc[te[0]]),
                    "test_last_step": int(d.step.iloc[te[-1]]),
                    **metrics(yte, pred),
                },
            )
        predictions.append(block)
        print(
            f"Fold {fold}: train {len(tr)}; test {len(te)}; positives {int(yte.sum())}",
            flush=True,
        )

    if pbar is not None:
        pbar.update(1)

    preds = pd.concat(predictions, ignore_index=True)
    assert preds.step.is_unique

    fold_df = pd.DataFrame(summaries)
    names = ["random_forest", "knn", "episode_tree", "categorical_naive_bayes"]
    pooled = []

    for name in names:
        pooled.append(
            {
                "model": name,
                "evaluated_rows": len(preds),
                "evaluated_suspicious": int(preds.truth_v2_suspicious.sum()),
                **metrics(preds.truth_v2_suspicious, preds[name + "_suspicious"]),
            },
        )

    pooled_df = pd.DataFrame(pooled).sort_values(["f1", "recall"], ascending=False)

    summary = {
        "input": relpath(input_path, PROJECT_ROOT),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "split": "five expanding file-order folds by episode",
        "features": FEATURES,
        "threshold": 0.5,
        "models": pooled_df.astype(object)
        .where(pd.notna(pooled_df), None)
        .to_dict(orient="records"),
        "initial_unscored_rows": len(d) - len(preds),
        "note": "Offline features use future context within each block; same journey, no independent validation.",
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    fold_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    pooled_df.to_csv(output_dir / "pooled_metrics.csv", index=False)
    preds.to_csv(output_dir / "out_of_fold_predictions.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf8",
    )

    if pbar is not None:
        pbar.update(1)

    print(pooled_df.to_string(index=False))


def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("supervised_v2_episode_features_cv.json"),
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)

    paths = load_config(args.config)["paths"]
    input_path = args.input or configured_path(paths, "input")
    output_dir = args.output_dir or configured_path(paths, "output_dir")

    validate_paths(files={"Input CSV": input_path}, new={"CV output directory": output_dir})

    if pbar is not None:
        pbar.update(1)

    run_cross_validation(input_path, output_dir, pbar=pbar)

if __name__ == "__main__":
    with tqdm(total=4, desc="v2 build", unit="stage") as pbar:
        main(pbar=pbar)
