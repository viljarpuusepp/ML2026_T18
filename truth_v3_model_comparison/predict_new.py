"""Apply the three full-fit models and two rule baselines to a new trajectory."""

import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(next(p for p in _ProjectPath(__file__).resolve().parents if (p / "pyproject.toml").is_file()) / "src"))


import argparse
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from trajectory_cleanup.io import read_source
from trajectory_cleanup.episode_features import FEATURES, legacy_episode_features as episode_features
from trajectory_cleanup.cell_features import make_context
from prepare_features import CLEAN_FEATURES, compile_v1, isolation_features

HERE = Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_csv", type=Path, help="One already filtered trajectory CSV"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--models", type=Path, default=HERE / "model_run/models")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    data, _ = read_source(args.input_csv)
    data = data.reset_index(drop=True)
    if data.step.isna().any() or data.step.duplicated().any():
        raise ValueError("step must be present and unique within this trajectory")
    raw, ep = episode_features(data)
    row_ep = raw.episode_id.to_numpy(dtype=int) - 1
    for field in ("indoor", "celltype_name"):
        if field not in data:
            data[field] = pd.NA
    checked, context = make_context(data)
    if not np.array_equal(checked.episode_id.to_numpy(), raw.episode_id.to_numpy()):
        raise ValueError("Cell context does not match episode definitions")
    values = context.to_numpy(dtype=np.float32)
    unknown = ~np.isfinite(values)
    x = np.column_stack((ep[FEATURES].to_numpy(dtype=np.float32),
                         np.where(unknown, 0, values), unknown.astype(np.float32)))
    ix = isolation_features(ep)[CLEAN_FEATURES].to_numpy(dtype=np.float32)
    x[~np.isfinite(x)] = np.nan
    ix[~np.isfinite(ix)] = np.nan
    knn = joblib.load(args.models / "knn.joblib")
    classes = list(knn["estimator"].classes_)
    score = np.empty(len(x), dtype=float)
    for start in range(0, len(x), 2048):
        stop = min(start + 2048, len(x))
        score[start:stop] = knn["estimator"].predict_proba(
            knn["preprocessor"].transform(x[start:stop])
        )[:, classes.index(True)]
    rare = joblib.load(args.models / "rare_cluster.joblib")
    clusters = rare["estimator"].predict(rare["preprocessor"].transform(x))
    iso = joblib.load(args.models / "isolation_forest.joblib")
    isolation_score = -iso["estimator"].score_samples(iso["imputer"].transform(ix))
    with tempfile.TemporaryDirectory() as tmp:
        sanitized = Path(tmp) / "input.csv"
        data.drop(columns=["suspicious"], errors="ignore").to_csv(
            sanitized, index=False
        )
        scope = {"INPUT_PATH": sanitized, "SCRATCH": Path(tmp)}
        exec(compile_v1(), scope)
        v1 = scope["d"]
    if v1.step.tolist() != data.step.tolist():
        raise ValueError("V1 changed record ordering")
    predictions = {
        "knn": (score >= knn["threshold"])[row_ep],
        "rare_cluster": np.isin(clusters, rare["rare_clusters"])[row_ep],
        "isolation_forest": (isolation_score >= iso["threshold"])[row_ep],
        "truth_v1": v1.suspicious.to_numpy(dtype=bool),
        "reachu": ~(data.cell_updated_flag.isna() & data.apn_name.ne("ims")).to_numpy(),
    }
    args.output.mkdir(parents=True)
    for name, flags in predictions.items():
        frame = data.copy()
        if "suspicious" in frame:
            if "input_suspicious" in frame:
                raise ValueError("Input already contains input_suspicious")
            frame.rename(columns={"suspicious": "input_suspicious"}, inplace=True)
        frame["suspicious"] = flags
        frame["model_suspicious"] = flags
        frame["prediction_scope"] = "full_fit_new_trajectory"
        frame.to_csv(args.output / f"{name}_labeled.csv", index=False)
        frame.loc[~flags].to_csv(args.output / f"{name}_retained.csv", index=False)
        frame.loc[flags].to_csv(args.output / f"{name}_suspicious.csv", index=False)
    print(f"Wrote {len(data):,} scored rows per method to {args.output}")


if __name__ == "__main__":
    main()
