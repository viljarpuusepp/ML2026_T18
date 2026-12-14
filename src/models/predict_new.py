"""Apply the three full-fit models and two rule baselines to a new trajectory."""

import argparse
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core.config import configured_path, load_config
from core.paths import ARTIFACTS_DIR
from core.validation import validate_paths
from preprocessing.prepare_features import (
    CLEAN_FEATURES,
    compile_v1,
    isolation_features,
)
from trajectory_cleanup.cell_features import make_context
from trajectory_cleanup.episode_features import (
    FEATURES,
    episode_features,
    legacy_episode_features,
)
from trajectory_cleanup.io import read_source


def read_data(data_path, version):
    if version == "v4":
        return pd.read_csv(data_path, low_memory=False)

    data, _ = read_source(data_path)

    return data.reset_index(drop=True)

def validate_data(data, version):
    if version not in ("v4", "v5"):
        if data.step.isna().any() or data.step.duplicated().any():
            raise ValueError("step must be present and unique within this trajectory")

    elif version == "v4":
        needed = ["step", "timestamp", "eci_nci", "network", "latitude", "longitude", "outer_radius"]

        if any(x not in data for x in needed):
            raise ValueError("Missing required column: " + ", ".join(x for x in needed if x not in data))

        if data.step.isna().any() or data.step.duplicated().any():
            raise ValueError("step must be unique and nonmissing")
    else:
        required = ["step", "timestamp", "eci_nci", "network", "latitude", "longitude", "outer_radius", "rat_id", "cell_updated_flag", "apn_name",
                "device_interface_type", "server", "application_name","message_name"]
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError("Missing required columns: " + ", ".join(missing))

def normalize_data(data):
    for field in ("indoor", "celltype_name"):
        if field not in data:
            data[field] = pd.NA

def validate_episodes(r, c, version):
    if version != "v5":
        if not np.array_equal(c.episode_id.to_numpy(), r.episode_id.to_numpy()):
            raise ValueError("Cell context does not match episode definitions")
    elif not np.array_equal(r.episode_id, c.episode_id):
        raise ValueError("Episode alignment failed")

def subset_data(data, version):
    dc = data.copy()

    if version not in ["v4", "v5"]:
        return dc

    return dc[
        [
            "step",
            "timestamp",
            "eci_nci",
            "network",
            "latitude",
            "longitude",
            "outer_radius",
            "indoor",
            "celltype_name",
        ]
    ]

def validate_row_sequence(v1, data, version):
    errormsg = "V1 changed record ordering" if version != "v5" else "V1 rule changed source row sequence"
    if v1.step.tolist() != data.step.tolist():
        raise ValueError(errormsg)

def preprocess_features(ds, rows, ep, version):

    if version == "v2":
        x = ep[FEATURES].to_numpy(dtype=np.float32)
    else:
        checked, context = make_context(ds)
        validate_episodes(rows, checked, version)

        values = context.to_numpy(dtype=np.float32)
        unknown = ~np.isfinite(values)
        x = np.column_stack(
            (
                ep[FEATURES].to_numpy(dtype=np.float32),
                np.where(unknown, 0, values),
                unknown.astype(np.float32),
            ),
        )

    ix = isolation_features(ep)[CLEAN_FEATURES].to_numpy(dtype=np.float32)
    x[~np.isfinite(x)] = np.nan
    ix[~np.isfinite(ix)] = np.nan

    return x, ix

def load_knn(model_path, x):
    knn = joblib.load(model_path)
    classes = list(knn["estimator"].classes_)
    score = np.empty(len(x), dtype=float)

    for start in range(0, len(x), 2048):
        stop = min(start + 2048, len(x))
        score[start:stop] = knn["estimator"].predict_proba(
            knn["preprocessor"].transform(x[start:stop]),
        )[:, classes.index(True)]

    return knn, score

def load_rare_clusters(model_path, x):
    rare = joblib.load(model_path)
    clusters = rare["estimator"].predict(rare["preprocessor"].transform(x))

    return rare, clusters

def load_isolation_forest(model_path, ix):
    iso = joblib.load(model_path)
    isolation_score = -iso["estimator"].score_samples(iso["imputer"].transform(ix))

    return iso, isolation_score

def main(argv=None):

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--root", type=Path, help="Comparison directory with fitted models")
    parser.add_argument("--input", type=Path, help="One already filtered trajectory CSV")
    parser.add_argument("--output", type=Path, help="New output directory")
    args = parser.parse_args(argv)

    version = args.version
    paths = load_config(args.config)["paths"] if args.config else {}
    root = args.root or configured_path(paths, "root") or ARTIFACTS_DIR / version
    input_path = args.input or configured_path(paths, "prediction_input")
    output_dir = args.output or configured_path(paths, "prediction_output")
    rules_path = configured_path(paths, "v1_rules")
    scratch_dir = configured_path(paths, "scratch")
    model_paths = root / "model_run/models"
    ensemble_paths = root / "ensemble_run/models"

    directories = {"Model bundles": model_paths}
    if scratch_dir is not None:
        directories["Scratch"] = scratch_dir
    validate_paths(files={"Trajectory": input_path}, directories=directories,
                   new={"Prediction output": output_dir})

    build_episode_features = (legacy_episode_features if version != "v5" else episode_features)

    data = read_data(input_path, version)
    validate_data(data, version)
    normalize_data(data)
    data_subset = subset_data(data, version)

    rows, ep = build_episode_features(data_subset)
    ids = rows.episode_id.to_numpy(dtype=np.int64) - 1
    x, ix = preprocess_features(data_subset, rows, ep, version)

    rare, clusters = load_rare_clusters(model_paths / "rare_cluster.joblib", x)
    iso, isolation_score = load_isolation_forest(model_paths / "isolation_forest.joblib", ix)

    predictions = {
        #"knn": (knn_score >= knn["threshold"])[ids],
        "rare_cluster": np.isin(clusters, rare["rare_clusters"])[ids],
        "isolation_forest": (isolation_score >= iso["threshold"])[ids],
    }

    if version != "v4":
        knn, knn_score = load_knn(model_paths / "knn.joblib", x)
        predictions = {"knn": (knn_score >= knn["threshold"])[ids], **predictions}

        with tempfile.TemporaryDirectory() as temp:
            sanitized = Path(temp) / "input.csv"
            data.drop(columns=["suspicious"], errors="ignore").to_csv(sanitized, index=False)
            scope = {"INPUT_PATH": sanitized, "SCRATCH": Path(temp)}
            exec(compile_v1(version, rules_path), scope)
            v1 = scope["d"]

        predictions["truth_v1"] = v1.suspicious.to_numpy(dtype=bool)
        predictions["reachu"] = ~(data.cell_updated_flag.isna() & data.apn_name.ne("ims")).to_numpy()
        validate_row_sequence(v1, data, version)

    scores = {}
    if version == "v5":
        scores = {}
        for name in ["random_forest", "hist_gradient_boosting"]:
            bundle = joblib.load(ensemble_paths / f"{name}.joblib")
            model = bundle["pipeline"]
            scores[name] = model.predict_proba(x)[:, list(model.classes_).index(True)][ids]
            predictions[name] = scores[name] >= bundle["threshold"]

        predictions["either_model"] = predictions["random_forest"] | predictions["hist_gradient_boosting"]
        predictions["both_models"] = predictions["random_forest"] & predictions["hist_gradient_boosting"]

    predscope = "full_fit_new_trajectory" if version not in ["v4", "v5"] else "full_fit_application"

    output_dir.mkdir(parents=True, exist_ok=False)

    for name, pred in predictions.items():
        frame = data.copy()
        if "suspicious" in frame:
            if "input_suspicious" in frame:
                raise ValueError("Input already contains input_suspicious")
            frame = frame.rename(columns={"suspicious": "input_suspicious"})

        frame["suspicious"] = pred
        frame["model_suspicious"] = pred
        frame["prediction_scope"] = predscope

        if version == "v4":
            if name == "rare_cluster":
                frame["cluster_id"] = clusters[ids]
            else:
                frame["isolation_score"] = isolation_score[ids]

        elif version == "v5":
            if name == "knn":
                frame["model_score"] = knn_score[ids]
            elif name == "isolation_forest":
                frame["anomaly_score"] = isolation_score[ids]
            elif name == "rare_cluster":
                frame["cluster_id"] = clusters[ids]
            elif name in scores:
                frame["model_score"] = scores[name]
            elif name in ["either_model", "both_models"]:
                frame["random_forest_score"] = scores["random_forest"]
                frame["hist_gradient_boosting_score"] = scores["hist_gradient_boosting"]

        pred_outputs = [
            ("labeled", np.ones(len(pred), bool)),
            ("retained", ~pred),
            ("suspicious", pred),
        ]

        if version == "v2":
            pred_outputs = pred_outputs[:-1]

        for suffix, mask in pred_outputs:
            frame.loc[mask].to_csv(output_dir / f"{name}_{suffix}.csv", index=False)

        if version == "v5":
            print(name, "records", len(frame), "flagged", int(pred.sum()), flush=True)

    if version != "v5":
        print(f"Wrote {len(data):,} scored rows per method to {output_dir}")


if __name__ == "__main__":
    main()
