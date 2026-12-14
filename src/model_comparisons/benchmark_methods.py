"""Time one full-data inference pass per method, including shared preprocessing."""
import argparse
import json
import platform
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from core.config import configured_path, load_config
from core.file_io import read_arrays
from core.validation import validate_paths
from model_comparisons.constants import BASE_METHODS
from trajectory_cleanup.episode_features import FEATURES
from trajectory_cleanup.episode_features import (
    legacy_episode_features as episode_features,
)
from trajectory_cleanup.features import compile_v1, isolation_features


@contextmanager
def measure(timings: dict, name: str, base_on: tuple[str, ...] = ()):
    """Measures time elapsed. AI-generated function."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        timings[name] = elapsed
        timings[f"{name}_total"] = elapsed + sum(timings[k] for k in base_on)


def benchmark_methods(root: Path, out: Path,
        timing_path: Path, environment_path: Path, rules_path: Path, scratch_dir: Path, *, pbar=None) -> None:

    manifest = json.loads((root / "prepared/manifest.json").read_text())
    expected = read_arrays(root / "model_run/full_fit_predictions.npz", BASE_METHODS)
    model_dir = root / "model_run/models"
    models = {}
    loads = {}

    for name in ["rare_cluster", "isolation_forest", "knn"]:
        start = time.perf_counter()
        models[name] = joblib.load(model_dir / f"{name}.joblib")
        loads[name] = time.perf_counter() - start

    v1 = compile_v1("v2", rules_path)
    if pbar is not None:
        pbar.update(1)

    rows = []

    timings = {}

    with tempfile.TemporaryDirectory(dir=scratch_dir) as temp, threadpool_limits(limits=4):
        scratch = Path(temp)

        for group in manifest["boundaries"]:
            name = group["trajectory_id"]
            a, b = group["row_start"], group["row_end"]
            path = root / "dataset/sources" / f"{name}.csv"

            with measure(timings, "read"):
                data = pd.read_csv(path, low_memory=False)

            with measure(timings, "reachu", base_on=("read",)):
                reachu = ~(data.cell_updated_flag.isna() & data.apn_name.ne("ims")).to_numpy()

            with measure(timings, "truth_v1", base_on=("read",)):
                filtered = scratch / "input.csv"
                data.drop(columns=["suspicious"], errors="ignore").to_csv(filtered, index=False)
                scope = {"INPUT_PATH": filtered, "SCRATCH": scratch}
                exec(v1, scope)
                v1_flags = scope["d"].suspicious.to_numpy(dtype=bool)

            with measure(timings, "episode"):
                raw, ep = episode_features(data)
                ids = raw.episode_id.to_numpy(dtype=int) - 1
                x = ep[FEATURES].to_numpy(dtype=np.float32, copy=True)
                x[~np.isfinite(x)] = np.nan

            with measure(timings, "rare_cluster", base_on=("read", "episode")):
                bundle = models["rare_cluster"]
                cluster = bundle["estimator"].predict(
                    bundle["preprocessor"].transform(x))
                rare = np.isin(cluster, bundle["rare_clusters"])[ids]

            with measure(timings, "isolation_forest", base_on=("read", "episode")):
                iso = isolation_features(ep).to_numpy(dtype=np.float32, copy=True)
                iso[~np.isfinite(iso)] = np.nan
                bundle = models["isolation_forest"]
                scores = -bundle["estimator"].score_samples(bundle["imputer"].transform(iso))
                forest = (scores >= bundle["threshold"])[ids]

            with measure(timings, "knn", base_on=("read", "episode")):
                bundle = models["knn"]
                knn = bundle["estimator"]
                scores = np.empty(len(ep), dtype=float)

                for off in range(0, len(ep), 2048):
                    end = min(off + 2048, len(ep))
                    scores[off:end] = knn.predict_proba(
                        bundle["preprocessor"].transform(x[off:end]),
                    )[:, list(knn.classes_).index(True)]
                knear = (scores >= bundle["threshold"])[ids]

            for method, flag in [
                    ("reachu", reachu),
                    ("truth_v1", v1_flags),
                    ("rare_cluster", rare),
                    ("isolation_forest", forest),
                    ("knn", knear),
                ]:

                n = int((flag != expected[method][a:b]).sum())
                if n:
                    raise AssertionError(f"{name} {method}: {n} prediction mismatches")

                episode_feature_s = timings.get("episode") if method in ["rare_cluster", "isolation_forest", "knn"] else 0.0

                rows.append(
                    {
                        "trajectory_id": name,
                        "method": method,
                        "records": len(data),
                        "input_read_s": timings.get("read"),
                        "episode_feature_s": episode_feature_s,
                        "method_additional_s": timings.get(method),
                        "total_inference_s": timings.get(f"{method}_total"),
                        "suspicious": int(flag.sum()),
                        "retained": int((~flag).sum()),
                    },
                )

            print(name, "rows", len(data), "KNN", round(timings.get("knn_total"), 2), "s", flush=True) # TODO: why KNN?

    if pbar is not None:
        pbar.update(1)

    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(timing_path, index=False, mode="x")

    with environment_path.open("x", encoding="utf-8") as output:
        json.dump(
            {
                "description": "One sequential wall-clock pass on this computer; includes source CSV reads. Model loading is reported separately. Timings are approximate and not out-of-fold model quality. Truth v1 includes a sanitized temporary CSV write and an additional read. ML methods use the shared 19-feature episode implementation.",
                "platform": platform.platform(),
                "processor": platform.processor(),
                "python": platform.python_version(),
                "threads_limit": 4,
                "model_load_seconds": loads,
            },
            output,
            indent=2,
        )

    if pbar is not None:
        pbar.update(1)

    print("Runtime measurements saved", flush=True)

def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("v2_comparison.json"))
    parser.add_argument("--root", type=Path)
    args = parser.parse_args(argv)

    paths = load_config(args.config)["paths"]
    root = args.root or configured_path(paths, "root")

    rules_path = configured_path(paths, "v1_rules")
    scratch_dir = configured_path(paths, "scratch")
    directories = {"Comparison": root}
    if scratch_dir is not None:
        directories["Scratch"] = scratch_dir
    validate_paths(directories=directories)

    out = root / "results"
    timing_path = out / "runtime_by_trajectory.csv"
    environment_path = out / "runtime_environment.json"
    validate_paths(new={"Runtime CSV": timing_path, "Runtime metadata": environment_path})

    if pbar is not None:
        pbar.update(1)

    benchmark_methods(root, out, timing_path=timing_path, environment_path=environment_path, rules_path=rules_path, scratch_dir=scratch_dir, pbar=pbar)

if __name__ == "__main__":
    with tqdm(total=4, desc="v2 benchmark", unit="stage") as pbar:
        main(pbar=pbar)
