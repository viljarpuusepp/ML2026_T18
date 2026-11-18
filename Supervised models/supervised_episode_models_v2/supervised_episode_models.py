"""Train or apply four supervised models using offline episode features.

Example, train on v2 and label the same data (in-sample):
  python supervised_episode_models.py --train ground_truth_v2_labeled.csv --input ground_truth_v2_labeled.csv --output-dir output

Example, reuse saved models on another trajectory:
  python supervised_episode_models.py --models-dir output/models --input Data_track1.csv --output-dir new_output

The input trajectory is processed as a complete sequence; features use both
previous and future episodes. The scores are not calibrated probabilities.
Original columns are preserved and model-specific flags are added.
"""

import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(next(p for p in _ProjectPath(__file__).resolve().parents if (p / "pyproject.toml").is_file()) / "src"))


import argparse
import csv
import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from trajectory_cleanup.episode_features import FEATURES, legacy_episode_features as episode_features
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, RobustScaler
from sklearn.tree import DecisionTreeClassifier

MODEL_NAMES = ("categorical_naive_bayes", "random_forest", "episode_tree", "knn")


def load_data(path, labels=False):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        header = f.readline()
    try:
        delimiter = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
    except csv.Error:
        delimiter = ","
    df = (
        pd.read_csv(
            path,
            sep=delimiter,
            decimal="," if delimiter == ";" else ".",
            low_memory=False,
        )
        .dropna(how="all")
        .reset_index(drop=True)
    )
    required = {
        "step",
        "timestamp",
        "eci_nci",
        "network",
        "latitude",
        "longitude",
        "outer_radius",
    } | ({"suspicious"} if labels else set())
    if required - set(df.columns):
        raise ValueError(
            f"Missing columns in {path}: {sorted(required - set(df.columns))}"
        )
    if df.empty or df.step.isna().any() or not df.step.is_unique:
        raise ValueError(
            f"{path}: steps must be unique, nonmissing, and data must not be empty"
        )
    for name in ("latitude", "longitude", "outer_radius"):
        df[name] = pd.to_numeric(df[name], errors="coerce")
    if (
        (~df.latitude.between(-90, 90) | ~df.longitude.between(-180, 180)).any()
        or df.outer_radius.isna().any()
        or (df.outer_radius < 0).any()
    ):
        raise ValueError(f"{path}: invalid coordinates or radius")
    if labels and (
        df.suspicious.isna().any()
        or not pd.api.types.is_bool_dtype(df.suspicious)
        or df.suspicious.nunique() != 2
    ):
        raise ValueError(
            "Training labels must contain both true and false with no missing values"
        )
    return df


def matrix(data):
    raw, ep = episode_features(data)
    feature_frame = raw[["step", "episode_id"]].merge(
        ep[["episode_id"] + FEATURES],
        on="episode_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if feature_frame.step.tolist() != data.step.tolist():
        raise RuntimeError("Feature merge altered row order")
    return feature_frame


def make_models():
    def prep():
        return [
            (
                "impute",
                SimpleImputer(
                    strategy="median", add_indicator=True, keep_empty_features=True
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
                )
            ]
        ),
        "knn": Pipeline(
            prep()
            + [
                (
                    "model",
                    KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1),
                )
            ]
        ),
        "episode_tree": Pipeline(
            prep()
            + [
                (
                    "model",
                    DecisionTreeClassifier(
                        max_depth=2, class_weight="balanced", random_state=42
                    ),
                )
            ]
        ),
    }


def train_models(X, y):
    trained = {}
    for name, model in make_models().items():
        model.fit(X, y)
        trained[name] = {"kind": "pipeline", "model": model}
    imputer = SimpleImputer(
        strategy="median", add_indicator=True, keep_empty_features=True
    )
    train = imputer.fit_transform(X)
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
        train = bins.fit_transform(train).astype(int)
    bayes = CategoricalNB(alpha=1.0, min_categories=np.maximum(bins.n_bins_, 1))
    bayes.fit(train, y)
    trained["categorical_naive_bayes"] = {
        "kind": "discrete_bayes",
        "imputer": imputer,
        "bins": bins,
        "model": bayes,
    }
    return trained


def predict(bundle, X):
    model = bundle["model"]
    if bundle["kind"] == "pipeline":
        values = X
    elif bundle["kind"] == "discrete_bayes":
        values = bundle["bins"].transform(bundle["imputer"].transform(X)).astype(int)
    else:
        raise ValueError("Unrecognized saved model format")
    return model.predict_proba(values)[:, list(model.classes_).index(True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--train", type=Path, help="Labeled CSV with suspicious true/false"
    )
    source.add_argument(
        "--models-dir", type=Path, help="Directory of previously trained model files"
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Trajectory CSV to label"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New output folder"
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Output directory must not already exist")
    data = load_data(args.input)
    reserved = (
        {"model_name", "model_score", "model_suspicious", "model_episode_id"}
        | set(FEATURES)
        | {
            "prev_model_retained_" + c
            for c in ("step", "timestamp", "latitude", "longitude")
        }
    )
    if reserved.intersection(data.columns):
        parser.error(
            "Input contains output column names; use original input instead: "
            + str(sorted(reserved.intersection(data.columns)))
        )
    if args.train:
        training = load_data(args.train, labels=True)
        train_features = matrix(training)
        bundles = train_models(train_features[FEATURES], training.suspicious)
        training_sha = hashlib.sha256(args.train.read_bytes()).hexdigest()
    else:
        bundles = {
            name: joblib.load(args.models_dir / (name + ".joblib"))
            for name in MODEL_NAMES
        }
        training_hashes = {bundle.get("training_sha256") for bundle in bundles.values()}
        if len(training_hashes) != 1:
            raise ValueError("Saved models were trained on different input files")
        training_sha = next(iter(training_hashes))
        for name, bundle in bundles.items():
            if bundle.get("feature_names") != FEATURES:
                raise ValueError(f"{name}: model feature schema mismatch")
    feature_frame = matrix(data)
    X = feature_frame[FEATURES]
    scored = []
    for name in MODEL_NAMES:
        score = predict(bundles[name], X)
        flag = score >= 0.5
        labeled = data.copy()
        labeled["model_episode_id"] = feature_frame.episode_id.to_numpy()
        for feature in FEATURES:
            labeled[feature] = X[feature].to_numpy()
        labeled["model_name"] = name
        labeled["model_score"] = score
        labeled["model_suspicious"] = flag
        if len(labeled) != len(data) or labeled.step.tolist() != data.step.tolist():
            raise RuntimeError("Prediction coverage mismatch")
        retained = labeled.loc[~labeled.model_suspicious].copy()
        for col in ("step", "timestamp", "latitude", "longitude"):
            retained["prev_model_retained_" + col] = retained[col].shift()
        scored.append((name, labeled, retained))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.train:
        model_dir = args.output_dir / "models"
        model_dir.mkdir()
        for name, bundle in bundles.items():
            bundle.update(
                {
                    "feature_names": FEATURES,
                    "sklearn_version": sklearn_version,
                    "training_sha256": training_sha,
                    "threshold": 0.5,
                }
            )
            joblib.dump(bundle, model_dir / (name + ".joblib"))
    summary = {
        "input": str(args.input),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "training_input": str(args.train) if args.train else None,
        "training_sha256": training_sha,
        "model_source": str(args.models_dir) if args.models_dir else None,
        "same_content_as_training": (
            hashlib.sha256(args.input.read_bytes()).hexdigest() == training_sha
            if training_sha
            else None
        ),
        "sklearn_version": sklearn_version,
        "threshold": 0.5,
        "records": len(data),
        "models": {},
    }
    for name, labeled, retained in scored:
        labeled.to_csv(args.output_dir / (name + "_labeled.csv"), index=False)
        retained.to_csv(args.output_dir / (name + "_retained.csv"), index=False)
        summary["models"][name] = {
            "flagged": int(labeled.model_suspicious.sum()),
            "retained": len(retained),
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
