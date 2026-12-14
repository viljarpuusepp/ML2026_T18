"""Train or apply four supervised models using offline episode features.

Example, train on v2 and label the same data (in-sample):
  python supervised_episode_models.py --train ground_truth_v2_labeled.csv --input ground_truth_v2_labeled.csv --output-dir output

Example, reuse saved models on another trajectory:
  python supervised_episode_models.py --models-dir output/models --input Data_track1.csv --output-dir new_output

The input trajectory is processed as a complete sequence; features use both
previous and future episodes. The scores are not calibrated probabilities.
Original columns are preserved and model-specific flags are added.
"""

import argparse
import csv
import hashlib
import json
import warnings
from os.path import relpath
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, RobustScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

from core.config import configured_path, load_config
from core.file_io import digest
from core.paths import PROJECT_ROOT
from core.validation import validate_paths
from trajectory_cleanup.episode_features import FEATURES
from trajectory_cleanup.episode_features import (
    legacy_episode_features as episode_features,
)

MODEL_NAMES = ("categorical_naive_bayes", "random_forest", "episode_tree", "knn")
DEFAULT_CONFIG = Path("supervised_episode_models_v2.json")

def validate_data(df, required, path):
    if required - set(df.columns):
        raise ValueError(
            f"Missing columns in {path}: {sorted(required - set(df.columns))}",
        )

    if df.empty or df.step.isna().any() or not df.step.is_unique:
        raise ValueError(
            f"{path}: steps must be unique, nonmissing, and data must not be empty",
        )

def validate_geodata(df, path):
    if (
        (~df.latitude.between(-90, 90) | ~df.longitude.between(-180, 180)).any()
        or df.outer_radius.isna().any()
        or (df.outer_radius < 0).any()
    ):
        raise ValueError(f"{path}: invalid coordinates or radius")

def validate_labels(df, labels):
    if labels and (
        df.suspicious.isna().any()
        or not pd.api.types.is_bool_dtype(df.suspicious)
        or df.suspicious.nunique() != 2
    ):
        raise ValueError(
            "Training labels must contain both true and false with no missing values",
        )

def load_data(path: Path, *, labels=False) -> pd.DataFrame:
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

    validate_data(df, required, path)

    for name in ("latitude", "longitude", "outer_radius"):
        df[name] = pd.to_numeric(df[name], errors="coerce")

    validate_geodata(df, path)
    validate_labels(df, labels)

    return df

def validate_io_columns(data, reserved):
    collisions = reserved.intersection(data.columns)
    if collisions:
        raise ValueError(
            "Input contains output column names; use original input instead: "
            + str(sorted(collisions)),
        )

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
                    KNeighborsClassifier(
                        n_neighbors=15, weights="distance", n_jobs=-1),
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


def train_models(X, y):
    trained = {}

    for name, model in make_models().items():
        model.fit(X, y)
        trained[name] = {"kind": "pipeline", "model": model}

    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)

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
        values = bundle["bins"].transform(
            bundle["imputer"].transform(X)).astype(int)
    else:
        raise ValueError("Unrecognized saved model format")

    return model.predict_proba(values)[:, list(model.classes_).index(True)]


def run_supervised_episode_models(
    input_path: Path, output_dir: Path, *,
    train_path: Path | None = None, models_dir: Path | None = None,
    pbar=None) -> None:

    data = load_data(input_path)

    reserved = (
        {"model_name", "model_score", "model_suspicious", "model_episode_id"}
        | set(FEATURES)
        | {
            "prev_model_retained_" + c
            for c in ("step", "timestamp", "latitude", "longitude")
        }
    )

    validate_io_columns(data, reserved)

    if train_path:
        training = load_data(train_path, labels=True)
        train_features = matrix(training)
        bundles = train_models(train_features[FEATURES], training.suspicious)
        training_sha = hashlib.sha256(train_path.read_bytes()).hexdigest()

    else:
        bundles = {
            name: joblib.load(models_dir / (name + ".joblib"))
            for name in MODEL_NAMES
        }

        training_hashes = {bundle.get("training_sha256")
                           for bundle in bundles.values()}

        if len(training_hashes) != 1:
            raise ValueError(
                "Saved models were trained on different input files")

        training_sha = next(iter(training_hashes))

        for name, bundle in bundles.items():
            if bundle.get("feature_names") != FEATURES:
                raise ValueError(f"{name}: model feature schema mismatch")

    if pbar is not None:
        pbar.update(1)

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

    if pbar is not None:
        pbar.update(1)

    output_dir.mkdir(parents=True, exist_ok=False)

    if train_path:
        model_dir = output_dir / "models"
        model_dir.mkdir()
        for name, bundle in bundles.items():
            bundle.update(
                {
                    "feature_names": FEATURES,
                    "sklearn_version": sklearn_version,
                    "training_sha256": training_sha,
                    "threshold": 0.5,
                },
            )
            joblib.dump(bundle, model_dir / (name + ".joblib"))

    input_sha = digest(input_path)
    summary = {
        "input": relpath(input_path, PROJECT_ROOT),
        "input_sha256": input_sha,
        "training_input": relpath(train_path, PROJECT_ROOT) if train_path else None,
        "training_sha256": training_sha,
        "model_source": relpath(models_dir, PROJECT_ROOT) if models_dir else None,
        "same_content_as_training": input_sha == training_sha if training_sha else None,
        "sklearn_version": sklearn_version,
        "threshold": 0.5,
        "records": len(data),
        "models": {},
    }

    for name, labeled, retained in scored:
        labeled.to_csv(output_dir / (name + "_labeled.csv"), index=False)

        retained.to_csv(output_dir /
                        (name + "_retained.csv"), index=False)

        summary["models"][name] = {
            "flagged": int(labeled.model_suspicious.sum()),
            "retained": len(retained),
        }

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")

    if pbar is not None:
        pbar.update(1)

    print(json.dumps(summary, indent=2))

def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help=f"Workflow preset (default: {DEFAULT_CONFIG})")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--train", type=Path, help="Labeled CSV with suspicious true/false")
    source.add_argument("--models-dir", type=Path, help="Directory of previously trained model files")
    parser.add_argument("--input", type=Path, help="Trajectory CSV to label")
    parser.add_argument("--output-dir", type=Path, help="New output folder")
    args = parser.parse_args(argv)

    paths = load_config(args.config or DEFAULT_CONFIG)["paths"]

    input_path = args.input or configured_path(paths, "input")
    output_dir = args.output_dir or configured_path(paths, "output_dir")
    train_path = args.train
    models_dir = args.models_dir

    if train_path is None and models_dir is None:
        train_path = configured_path(paths, "train")
        models_dir = configured_path(paths, "models_dir")

    if (train_path is None) == (models_dir is None):
        parser.error("Provide exactly one of train_path or models_dir")

    files = {"Input CSV": input_path}
    model_directories = {}

    if train_path is not None:
        files["Training CSV"] = train_path
    else:
        model_directories["Saved models"] = models_dir

    validate_paths(files=files, directories=model_directories,new={"Supervised output directory": output_dir})

    if pbar is not None:
        pbar.update(1)

    run_supervised_episode_models(input_path, output_dir, train_path=train_path, models_dir=models_dir, pbar=pbar)


if __name__ == "__main__":
    with tqdm(total=4, desc="v2 build", unit="stage") as pbar:
        main(pbar=pbar)
