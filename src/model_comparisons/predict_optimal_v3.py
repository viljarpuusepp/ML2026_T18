"""Apply the selected Truth v3 full-fit comparison models to one trajectory."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from core.validation import require_writable_run
from model_comparisons.optimal_v3 import METHODS, SUPERVISED, predict
from trajectory_cleanup.feature_builder import FeatureBuilder
from trajectory_cleanup.features import compile_v1
from trajectory_cleanup.io import read_source
from trajectory_cleanup.output_paths import available_output_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path, help="Completed optimal Truth v3 run")
    p.add_argument("--input", required=True, type=Path, help="One already application-filtered trajectory")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    out = available_output_path(require_writable_run(a.output))
    data, _ = read_source(a.input)
    builder = FeatureBuilder()
    built = builder.transform(data)
    row_ep = built.row_episode
    first = np.r_[True, row_ep[1:] != row_ep[:-1]]
    x = np.column_stack([built.episode[row_ep], first]).astype(built.episode.dtype)
    matrix = dict(x=x, row_ep=row_ep, first=first)
    feature_names = [*builder.names, "is_first_record_of_episode"]
    model_dir = a.root / "model_run/models"
    results = {}
    with threadpool_limits(limits=a.threads):
        for method in SUPERVISED:
            model = joblib.load(model_dir / f"{method}.joblib")
            if model["features"] != feature_names:
                raise ValueError(f"{method}: saved model expects a different feature definition")
            scores = predict(model["pipeline"], matrix, np.arange(len(x)), 2048)
            results[method] = {"flags": scores >= model["threshold"], "model_score": scores,
                               "decision_threshold": model["threshold"]}
        rare = joblib.load(model_dir / "rare_cluster.joblib")
        if rare["features"] != builder.names:
            raise ValueError("Rare cluster feature definition differs")
        cluster = rare["pipeline"].predict(built.episode)[row_ep]
        results["rare_cluster"] = {"flags": np.isin(cluster, rare["rare_clusters"]), "cluster_id": cluster}
        iso = joblib.load(model_dir / "isolation_forest.joblib")
        if iso["features"] != builder.isolation_names:
            raise ValueError("Isolation Forest feature definition differs")
        scores = -iso["pipeline"].score_samples(built.isolation)[row_ep]
        results["isolation_forest"] = {"flags": scores >= iso["threshold"], "model_score": scores,
                                       "decision_threshold": iso["threshold"]}
    results["either_model"] = {"flags": results["random_forest"]["flags"] | results["hist_gradient_boosting"]["flags"]}
    results["both_models"] = {"flags": results["random_forest"]["flags"] & results["hist_gradient_boosting"]["flags"]}
    results["reachu"] = {"flags": ~(data.cell_updated_flag.isna() & data.apn_name.ne("ims")).to_numpy()}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.csv"
        data.drop(columns=["suspicious"], errors="ignore").to_csv(path,index=False)
        scope = {"INPUT_PATH": path, "SCRATCH": Path(tmp)}
        exec(compile_v1("v5"), scope)
        rule = scope["d"]
        if not rule.step.equals(data.step.reset_index(drop=True)):
            # Validate row keys independent of possible index/number dtype differences.
            if not np.array_equal(rule.step.to_numpy(), data.step.to_numpy()):
                raise ValueError("Truth v1 rule changed row sequence")
        results["truth_v1"] = {"flags": rule.suspicious.to_numpy(dtype=bool)}
    if "suspicious" in data:
        if "input_suspicious" in data:
            raise ValueError("Input already contains input_suspicious")
        data = data.rename(columns={"suspicious":"input_suspicious"})
    out.mkdir(parents=True, exist_ok=False)
    comparison = data[["step","timestamp","latitude","longitude"]].copy()
    for name in METHODS:
        item = results[name]
        flags = item["flags"]
        frame = data.copy()
        frame["suspicious"] = flags
        frame["model_suspicious"] = flags
        frame["is_first_record_of_episode"] = first
        frame["prediction_scope"] = "full_fit_application"
        for col,value in item.items():
            if col != "flags":
                frame[col] = value
        comparison[f"full_{name}_suspicious"] = flags
        for suffix, mask in (("labeled", np.ones(len(flags),bool)), ("retained", ~flags), ("suspicious", flags)):
            frame.loc[mask].to_csv(out/f"{name}_{suffix}.csv",index=False)
        print(f"{name}: {int((~flags).sum()):,}/{len(flags):,} retained",flush=True)
    comparison.to_csv(out/f"{a.input.stem}_comparison.csv",index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
