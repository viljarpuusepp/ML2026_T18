"""Train grouped KNN, rare-cluster and Isolation Forest; evaluate baselines.

All preprocessing and threshold selection are fit within each training fold.
KNN keeps one training sample per record, but scores identical episode features
once and expands predictions to their source records.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from core.config import configured_path, load_config
from core.paths import ARTIFACTS_DIR, DATA_DIR
from core.validation import validate_paths

THRESHOLDS = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90])
METHODS = ["rare_cluster", "isolation_forest", "knn", "truth_v1", "reachu"]


def knn_fit(x_episode, episode_by_row, row_indices, y):
    x = x_episode[episode_by_row[row_indices]]
    pre = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="median", add_indicator=True, keep_empty_features=True,
                ),
            ),
            ("scale", RobustScaler()),
        ],
    )
    values = pre.fit_transform(x)
    model = KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=1)
    model.fit(values, y[row_indices])
    del x, values
    return pre, model


def knn_predict(model, x_episode, episode_by_row, row_indices):
    pre, knn = model
    eps, reverse = np.unique(episode_by_row[row_indices], return_inverse=True)
    out = np.empty(len(eps), dtype=np.float64)
    for start in range(0, len(eps), 2048):
        end = min(start + 2048, len(eps))
        transformed = pre.transform(x_episode[eps[start:end]])
        out[start:end] = knn.predict_proba(transformed)[
            :, list(knn.classes_).index(True),
        ]
    return out[reverse]


def choose_threshold(y, scores):
    values = []
    for threshold in THRESHOLDS:
        pred = scores >= threshold
        tp = int((y & pred).sum())
        fp = int((~y & pred).sum())
        fn = int((y & ~pred).sum())
        denominator = 2 * tp + fp + fn
        values.append((2 * tp / denominator if denominator else 0.0, float(threshold)))
    return max(values)[1]


def tune_threshold(x, row_ep, groups, train_rows, y):
    # Grouped inner folds: each scored trajectory is absent from its fit.
    subset_groups = groups[train_rows]
    scores = np.full(len(train_rows), np.nan)
    for j, (fit_idx, val_idx) in enumerate(
        GroupKFold(n_splits=2).split(train_rows, y[train_rows], subset_groups), 1,
    ):
        fit_rows = train_rows[fit_idx]
        val_rows = train_rows[val_idx]
        assert not set(groups[fit_rows]).intersection(groups[val_rows])
        print(
            f"  KNN inner {j}/2: fit {len(fit_rows):,}; score {len(val_rows):,}",
            flush=True,
        )
        model = knn_fit(x, row_ep, fit_rows, y)
        scores[val_idx] = knn_predict(model, x, row_ep, val_rows)
        del model
        gc.collect()
    if not np.isfinite(scores).all():
        raise AssertionError("Incomplete inner scores")
    return choose_threshold(y[train_rows], scores)


def fit_unsupervised(x, iso, train_ep):
    rare_pre = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="median", add_indicator=True, keep_empty_features=True,
                ),
            ),
            ("scale", RobustScaler()),
        ],
    )
    rare_x = rare_pre.fit_transform(x[train_ep])
    rare = KMeans(n_clusters=8, n_init=10, random_state=42).fit(rare_x)
    sizes = np.bincount(rare.labels_, minlength=8)
    rare_ids = np.flatnonzero(sizes / len(train_ep) <= 0.05)
    imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    iso_x = imp.fit_transform(iso[train_ep])
    forest = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(iso_x)
    cutoff = float(np.quantile(-forest.score_samples(iso_x), 0.95))
    return {
        "rare_pre": rare_pre,
        "rare": rare,
        "rare_ids": rare_ids,
        "cluster_sizes": sizes,
        "iso_imputer": imp,
        "iso": forest,
        "iso_cutoff": cutoff,
    }


def predict_unsupervised(bundle, x, iso, test_ep):
    clusters = bundle["rare"].predict(bundle["rare_pre"].transform(x[test_ep]))
    score = -bundle["iso"].score_samples(bundle["iso_imputer"].transform(iso[test_ep]))
    return (
        np.isin(clusters, bundle["rare_ids"]),
        score >= bundle["iso_cutoff"],
        score,
        clusters,
    )


def train_models(prepared_dir: Path, features_path: Path, output_dir: Path, version: str, *, pbar=None) -> None:

    data = np.load(features_path)

    x = data["episode_x"]
    iso = data["isolation_x"]
    row_ep = data["row_episode"]
    groups = data["row_group"]
    ep_groups = data["episode_group"]
    y = data["truth"]
    #manual = data["manual"]
    x[~np.isfinite(x)] = np.nan
    iso[~np.isfinite(iso)] = np.nan
    n = len(y)
    ids = np.arange(n)
    fold_id = np.full(n, -1, dtype=np.int8)
    flags = {m: np.zeros(n, dtype=bool) for m in METHODS}
    flags["truth_v1"] = data["v1"].copy()
    flags["reachu"] = data["reachu"].copy()
    raw_scores = np.full(n, np.nan, dtype=np.float32)
    iso_scores = np.full(n, np.nan, dtype=np.float32)
    cluster_ids = np.full(n, -1, dtype=np.int8)
    fold_details = []
    started = time.monotonic()
    print(
        f"Loaded {n:,} rows / {len(x):,} episodes / {len(np.unique(groups))} trajectories",
        flush=True,
    )

    with threadpool_limits(limits=4):
        for fold, (train, test) in enumerate(
            GroupKFold(n_splits=5).split(ids, y, groups), 1,
        ):
            assert not set(groups[train]).intersection(groups[test])
            train_ep = np.flatnonzero(np.isin(ep_groups, np.unique(groups[train])))
            test_ep = np.flatnonzero(np.isin(ep_groups, np.unique(groups[test])))
            print(
                f"Fold {fold}/5: train {len(train):,}; test {len(test):,}; elapsed {time.monotonic() - started:.0f}s",
                flush=True,
            )
            threshold = tune_threshold(x, row_ep, groups, train, y)
            print(f"  threshold {threshold:.2f}; scoring outer fold", flush=True)
            model = knn_fit(x, row_ep, train, y)
            score = knn_predict(model, x, row_ep, test)
            raw_scores[test] = score
            flags["knn"][test] = score >= threshold
            del model
            gc.collect()
            u = fit_unsupervised(x, iso, train_ep)
            r, isol, iscore, cluster = predict_unsupervised(u, x, iso, test_ep)
            temp_r = np.zeros(len(x), dtype=bool)
            temp_i = np.zeros(len(x), dtype=bool)
            temp_s = np.zeros(len(x), dtype=np.float32)
            temp_c = np.full(len(x), -1, dtype=np.int8)
            temp_r[test_ep] = r
            temp_i[test_ep] = isol
            temp_s[test_ep] = iscore
            temp_c[test_ep] = cluster
            flags["rare_cluster"][test] = temp_r[row_ep[test]]
            flags["isolation_forest"][test] = temp_i[row_ep[test]]
            iso_scores[test] = temp_s[row_ep[test]]
            cluster_ids[test] = temp_c[row_ep[test]]
            fold_id[test] = fold
            fold_details.append(
                {
                    "fold": fold,
                    "training_groups": [int(v) for v in np.unique(groups[train])],
                    "test_groups": [int(v) for v in np.unique(groups[test])],
                    "knn_threshold": threshold,
                    "rare_clusters": u["rare_ids"].tolist(),
                    "cluster_sizes": u["cluster_sizes"].tolist(),
                    "isolation_cutoff": u["iso_cutoff"],
                },
            )
            np.savez(
                output_dir / f"fold_{fold}_checkpoint.npz",
                test=test,
                knn_score=score,
                rare=flags["rare_cluster"][test],
                isolation=flags["isolation_forest"][test],
                isolation_score=iso_scores[test],
                cluster=cluster_ids[test],
                threshold=np.array(threshold),
            )
            del u
            gc.collect()
    assert (fold_id > 0).all() and np.isfinite(raw_scores).all()
    oof = {
        "fold": fold_id,
        "knn_score": raw_scores,
        "isolation_score": iso_scores,
        "cluster_id": cluster_ids,
        **flags,
    }
    np.savez(output_dir / "oof_predictions.npz", **oof)

    if pbar is not None:
        pbar.update(1)

    full_threshold = choose_threshold(y, raw_scores)
    print(
        f"Refitting final full-data models; KNN threshold {full_threshold:.2f}",
        flush=True,
    )
    with threadpool_limits(limits=4):
        k = knn_fit(x, row_ep, ids, y)
        full_score = knn_predict(k, x, row_ep, ids)
        u = fit_unsupervised(x, iso, np.arange(len(x)))
        rr, ii, isc, cc = predict_unsupervised(u, x, iso, np.arange(len(x)))

    if pbar is not None:
        pbar.update(1)

    full = {
        "knn_score": full_score.astype(np.float32),
        "isolation_score": isc[row_ep].astype(np.float32),
        "cluster_id": cc[row_ep].astype(np.int8),
        "rare_cluster": rr[row_ep],
        "isolation_forest": ii[row_ep],
        "knn": full_score >= full_threshold,
        "truth_v1": data["v1"],
        "reachu": data["reachu"],
    }

    np.savez(output_dir / "full_fit_predictions.npz", **full)
    models = output_dir / "models"
    models.mkdir()
    joblib.dump(
        {
            "preprocessor": k[0],
            "estimator": k[1],
            "threshold": full_threshold,
            "positive_class": True,
        },
        models / "knn.joblib",
        compress=0,
    )
    joblib.dump(
        {
            "preprocessor": u["rare_pre"],
            "estimator": u["rare"],
            "rare_clusters": u["rare_ids"],
            "cluster_sizes": u["cluster_sizes"],
        },
        models / "rare_cluster.joblib",
    )
    joblib.dump(
        {
            "imputer": u["iso_imputer"],
            "estimator": u["iso"],
            "threshold": u["iso_cutoff"],
        },
        models / "isolation_forest.joblib",
    )

    V3_NOTE = (
    "OOF scores use held-out trajectories; full-fit predictions are in-sample. "
    "Reference labels include direct manual, inferred duplicate and Truth v1 rule-derived decisions."
    )

    MODEL_NOTES = {
        "v2": (
            "OOF scores have unseen trajectories; full-fit predictions are in-sample. "
            "Labels missing on uninspected days were assumed negative."
        ),
        "v3": V3_NOTE,
        "v4": V3_NOTE,
        "v3_with_first": (
            "OOF scores have unseen trajectories; full-fit predictions are in-sample. "
            "Labels missing on uninspected days were assumed negative."
        ),
        "v5": (
            "OOF scores use held-out trajectories; full-fit predictions are in-sample. "
            "V5 reference is the union of v3 and v4 pattern decisions."
        ),
    }

    meta = {
        "folds": fold_details,
        "full_knn_threshold": full_threshold,
        "full_rare_clusters": u["rare_ids"].tolist(),
        "full_isolation_cutoff": u["iso_cutoff"],
        "knn_thresholds": THRESHOLDS.tolist(),
        "note": MODEL_NOTES[version],
        }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf8",
    )

    if pbar is not None:
        pbar.update(1)

    print(f"Modeling finished in {time.monotonic() - started:.0f}s", flush=True)


def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    config = args.config or (Path("v2_comparison.json") if args.version == "v2" else None)
    paths = load_config(config)["paths"] if config else {}
    root = args.root or configured_path(paths, "root")
    input_root = root or DATA_DIR / args.version
    output_root = root or ARTIFACTS_DIR / args.version
    prepared_dir = args.prepared or input_root / "prepared"
    output_dir = args.output or output_root / "model_run"

    features_path = prepared_dir / "features.npz"
    validate_paths(files={"Prepared features": features_path}, new={"Model output directory": output_dir})
    output_dir.mkdir(parents=True, exist_ok=False)

    if pbar is not None:
        pbar.update(1)

    train_models(prepared_dir, features_path, output_dir, args.version, pbar=pbar)


if __name__ == "__main__":
    with tqdm(total=4, desc="Train models", unit="stage") as pbar:
        main(pbar=pbar)
