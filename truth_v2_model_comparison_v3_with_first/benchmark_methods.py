"""Time one full-data inference pass per method, including shared preprocessing."""

import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(next(p for p in _ProjectPath(__file__).resolve().parents if (p / "pyproject.toml").is_file()) / "src"))


from pathlib import Path
import json
import platform
import tempfile
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from trajectory_cleanup.episode_features import FEATURES, legacy_episode_features as episode_features
from prepare_features import compile_v1, isolation_features

HERE = Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name


def main():
    manifest = json.loads((HERE / "prepared/manifest.json").read_text())
    expected = np.load(HERE / "model_run/full_fit_predictions.npz")
    root = HERE / "model_run/models"
    models = {}
    loads = {}
    for name in ["rare_cluster", "isolation_forest", "knn"]:
        start = time.perf_counter()
        models[name] = joblib.load(root / f"{name}.joblib")
        loads[name] = time.perf_counter() - start
    v1 = compile_v1()
    rows = []
    with tempfile.TemporaryDirectory() as temp, threadpool_limits(limits=4):
        scratch = Path(temp)
        for group in manifest["boundaries"]:
            name = group["trajectory_id"]
            a, b = group["row_start"], group["row_end"]
            path = HERE / "dataset/sources" / f"{name}.csv"
            start = time.perf_counter()
            data = pd.read_csv(path, low_memory=False)
            read_s = time.perf_counter() - start
            start = time.perf_counter()
            reachu = ~(
                data.cell_updated_flag.isna() & data.apn_name.ne("ims")
            ).to_numpy()
            reachu_s = time.perf_counter() - start
            start = time.perf_counter()
            filtered = scratch / "input.csv"
            data.drop(columns=["suspicious"], errors="ignore").to_csv(
                filtered, index=False
            )
            scope = {"INPUT_PATH": filtered, "SCRATCH": scratch}
            exec(v1, scope)
            v1_flags = scope["d"].suspicious.to_numpy(dtype=bool)
            v1_s = time.perf_counter() - start
            start = time.perf_counter()
            raw, ep = episode_features(data)
            ids = raw.episode_id.to_numpy(dtype=int) - 1
            x = ep[FEATURES].to_numpy(dtype=np.float32, copy=True)
            x[~np.isfinite(x)] = np.nan
            episode_s = time.perf_counter() - start
            start = time.perf_counter()
            bundle = models["rare_cluster"]
            cluster = bundle["estimator"].predict(bundle["preprocessor"].transform(x))
            rare = np.isin(cluster, bundle["rare_clusters"])[ids]
            rare_s = time.perf_counter() - start
            start = time.perf_counter()
            iso = isolation_features(ep).to_numpy(dtype=np.float32, copy=True)
            iso[~np.isfinite(iso)] = np.nan
            bundle = models["isolation_forest"]
            scores = -bundle["estimator"].score_samples(
                bundle["imputer"].transform(iso)
            )
            forest = (scores >= bundle["threshold"])[ids]
            forest_s = time.perf_counter() - start
            start = time.perf_counter()
            bundle = models["knn"]
            knn = bundle["estimator"]
            scores = np.empty(len(ep), dtype=float)
            for off in range(0, len(ep), 2048):
                end = min(off + 2048, len(ep))
                scores[off:end] = knn.predict_proba(
                    bundle["preprocessor"].transform(x[off:end])
                )[:, list(knn.classes_).index(True)]
            knear = (scores >= bundle["threshold"])[ids]
            knn_s = time.perf_counter() - start
            for method, flag, seconds in [
                ("reachu", reachu, read_s + reachu_s),
                ("truth_v1", v1_flags, read_s + v1_s),
                ("rare_cluster", rare, read_s + episode_s + rare_s),
                ("isolation_forest", forest, read_s + episode_s + forest_s),
                ("knn", knear, read_s + episode_s + knn_s),
            ]:
                n = int((flag != expected[method][a:b]).sum())
                if n:
                    raise AssertionError(f"{name} {method}: {n} prediction mismatches")
                rows.append(
                    {
                        "trajectory_id": name,
                        "method": method,
                        "records": len(data),
                        "input_read_s": read_s,
                        "episode_feature_s": episode_s
                        if method in ["rare_cluster", "isolation_forest", "knn"]
                        else 0.0,
                        "method_additional_s": {
                            "reachu": reachu_s,
                            "truth_v1": v1_s,
                            "rare_cluster": rare_s,
                            "isolation_forest": forest_s,
                            "knn": knn_s,
                        }[method],
                        "total_inference_s": seconds,
                        "suspicious": int(flag.sum()),
                        "retained": int((~flag).sum()),
                    }
                )
            print(
                name,
                "rows",
                len(data),
                "KNN",
                round(read_s + episode_s + knn_s, 2),
                "s",
                flush=True,
            )
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "runtime_by_trajectory.csv", index=False)
    (out / "runtime_environment.json").write_text(
        json.dumps(
            {
                "description": "One sequential wall-clock pass on this computer; includes source CSV reads. Model loading is reported separately. Timings are approximate and not out-of-fold model quality. Truth v1 includes a sanitized temporary CSV write and an additional read. ML methods use the shared 19-feature episode implementation.",
                "platform": platform.platform(),
                "processor": platform.processor(),
                "python": platform.python_version(),
                "threads_limit": 4,
                "model_load_seconds": loads,
            },
            indent=2,
        ),
        encoding="utf8",
    )
    print("Runtime measurements saved", flush=True)


if __name__ == "__main__":
    main()
