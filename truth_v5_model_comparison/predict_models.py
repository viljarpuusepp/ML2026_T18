"""Apply full-fit V5 models and rules to one trajectory CSV."""

import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(next(p for p in _ProjectPath(__file__).resolve().parents if (p / "pyproject.toml").is_file()) / "src"))


from pathlib import Path
import argparse
import tempfile
import joblib
import numpy as np
import pandas as pd
from trajectory_cleanup.io import read_source
from trajectory_cleanup.episode_features import FEATURES, episode_features
from trajectory_cleanup.cell_features import make_context
from prepare_features import CLEAN_FEATURES, isolation_features, compile_v1

HERE = Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError("Choose a new output directory")
data, _ = read_source(args.input)
data = data.reset_index(drop=True)
required = [
    "step",
    "timestamp",
    "eci_nci",
    "network",
    "latitude",
    "longitude",
    "outer_radius",
    "rat_id",
    "cell_updated_flag",
    "apn_name",
    "device_interface_type",
    "server",
    "application_name",
    "message_name",
]
missing = [k for k in required if k not in data]
if missing:
    raise ValueError("Missing required columns: " + ", ".join(missing))
for k in ["indoor", "celltype_name"]:
    if k not in data:
        data[k] = pd.NA
# Only the measurements required for feature creation enter the models.
raw = data[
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
].copy()
rows, ep = episode_features(raw)
other, cx = make_context(raw)
if not np.array_equal(rows.episode_id, other.episode_id):
    raise ValueError("Episode alignment failed")
ids = rows.episode_id.to_numpy(dtype=int) - 1
cell = cx.to_numpy(dtype=np.float32)
unknown = ~np.isfinite(cell)
x = np.column_stack(
    (
        ep[FEATURES].to_numpy(dtype=np.float32),
        np.where(unknown, 0, cell),
        unknown.astype(np.float32),
    )
)
iso = isolation_features(ep)[CLEAN_FEATURES].to_numpy(dtype=np.float32)
x[~np.isfinite(x)] = np.nan
iso[~np.isfinite(iso)] = np.nan
knn = joblib.load(HERE / "model_run/models/knn.joblib")
score = np.empty(len(x))
for a in range(0, len(x), 2048):
    score[a : a + 2048] = knn["estimator"].predict_proba(
        knn["preprocessor"].transform(x[a : a + 2048])
    )[:, list(knn["estimator"].classes_).index(True)]
rare = joblib.load(HERE / "model_run/models/rare_cluster.joblib")
clusters = rare["estimator"].predict(rare["preprocessor"].transform(x))
forest = joblib.load(HERE / "model_run/models/isolation_forest.joblib")
iscore = -forest["estimator"].score_samples(forest["imputer"].transform(iso))
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp) / "input.csv"
    data.drop(columns=["suspicious"], errors="ignore").to_csv(path, index=False)
    scope = {"INPUT_PATH": path, "SCRATCH": Path(temp)}
    exec(compile_v1(), scope)
    v1 = scope["d"]
if v1.step.tolist() != data.step.tolist():
    raise ValueError("V1 rule changed source row sequence")
flags = {
    "rare_cluster": np.isin(clusters, rare["rare_clusters"])[ids],
    "isolation_forest": (iscore >= forest["threshold"])[ids],
    "knn": (score >= knn["threshold"])[ids],
    "truth_v1": v1.suspicious.to_numpy(dtype=bool),
    "reachu": ~(data.cell_updated_flag.isna() & data.apn_name.ne("ims")).to_numpy(),
}
scores = {}
for name in ["random_forest", "hist_gradient_boosting"]:
    bundle = joblib.load(HERE / "ensemble_run/models" / f"{name}.joblib")
    model = bundle["pipeline"]
    scores[name] = model.predict_proba(x)[:, list(model.classes_).index(True)][ids]
    flags[name] = scores[name] >= bundle["threshold"]
flags["either_model"] = flags["random_forest"] | flags["hist_gradient_boosting"]
flags["both_models"] = flags["random_forest"] & flags["hist_gradient_boosting"]
args.output.mkdir(parents=True)
for name, pred in flags.items():
    frame = data.copy()
    if "suspicious" in frame:
        if "input_suspicious" in frame:
            raise ValueError("Input already contains input_suspicious")
        frame = frame.rename(columns={"suspicious": "input_suspicious"})
    frame["suspicious"] = pred
    frame["model_suspicious"] = pred
    frame["prediction_scope"] = "full_fit_application"
    if name == "knn":
        frame["model_score"] = score[ids]
    elif name == "isolation_forest":
        frame["anomaly_score"] = iscore[ids]
    elif name == "rare_cluster":
        frame["cluster_id"] = clusters[ids]
    elif name in scores:
        frame["model_score"] = scores[name]
    elif name in ["either_model", "both_models"]:
        frame["random_forest_score"] = scores["random_forest"]
        frame["hist_gradient_boosting_score"] = scores["hist_gradient_boosting"]
    for suffix, mask in [
        ("labeled", np.ones(len(pred), bool)),
        ("retained", ~pred),
        ("suspicious", pred),
    ]:
        frame.loc[mask].to_csv(args.output / f"{name}_{suffix}.csv", index=False)
    print(name, "records", len(frame), "flagged", int(pred.sum()), flush=True)
