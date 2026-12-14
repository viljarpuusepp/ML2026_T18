"""Fit rare-cluster and clean Isolation Forest with trajectory-held-out folds."""
import argparse
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from core.validation import validate_paths
from models.train_models import fit_unsupervised, predict_unsupervised


def train_unsupervised(out, features):

    z = np.load(features)
    x = z["episode_x"]
    iso = z["isolation_x"]
    row_ep = z["row_episode"]
    groups = z["row_group"]
    egroups = z["episode_group"]
    n = len(row_ep)
    folds = np.zeros(n, np.int8)
    rare = np.zeros(n, bool)
    isolation = np.zeros(n, bool)
    scores = np.zeros(n, np.float32)
    clusters = np.zeros(n, np.int8)
    meta = []
    start = time.monotonic()

    with threadpool_limits(limits=4):
        for f, (train, test) in enumerate(GroupKFold(n_splits=5).split(np.arange(n), groups=groups), 1):
            tr = np.unique(groups[train])
            te = np.unique(groups[test])
            assert not set(tr) & set(te)

            etrain = np.flatnonzero(np.isin(egroups, tr))
            etest = np.flatnonzero(np.isin(egroups, te))
            print(f"Fold {f}/5: {len(train):,} train rows, {len(test):,} held-out rows; {len(etrain):,} training episodes", flush=True)

            m = fit_unsupervised(x, iso, etrain)
            r, i, score, cl = predict_unsupervised(m, x, iso, etest)
            ep_r = np.zeros(len(x), bool)
            ep_i = np.zeros(len(x), bool)
            ep_s = np.zeros(len(x), np.float32)
            ep_c = np.zeros(len(x), np.int8)
            ep_r[etest] = r
            ep_i[etest] = i
            ep_s[etest] = score
            ep_c[etest] = cl
            rare[test] = ep_r[row_ep[test]]
            isolation[test] = ep_i[row_ep[test]]
            scores[test] = ep_s[row_ep[test]]
            clusters[test] = ep_c[row_ep[test]]
            folds[test] = f

            meta.append({"fold": f,
                        "train_groups": tr.tolist(), "test_groups": te.tolist(),
                        "cluster_sizes": m["cluster_sizes"].tolist(), "rare_clusters": m["rare_ids"].tolist(),
                        "isolation_cutoff": m["iso_cutoff"]})

            np.savez(out/f"fold_{f}.npz", test=test,
                    rare_cluster=rare[test], isolation_forest=isolation[test], isolation_score=scores[test], cluster_id=clusters[test])
            del m
            gc.collect()

        assert (folds > 0).all()

        np.savez(out/"oof_predictions.npz", fold=folds, rare_cluster=rare,
                isolation_forest=isolation, isolation_score=scores, cluster_id=clusters)
        print("Refitting on all trajectories for reusable full-fit models.", flush=True)

        m = fit_unsupervised(x, iso, np.arange(len(x)))
        r, i, score, cl = predict_unsupervised(m, x, iso, np.arange(len(x)))

        np.savez(out/"full_fit_predictions.npz",
                rare_cluster=r[row_ep], isolation_forest=i[row_ep], isolation_score=score[row_ep], cluster_id=cl[row_ep])

        modeldir = out/"models"
        modeldir.mkdir()

        joblib.dump({"preprocessor": m["rare_pre"], "estimator": m["rare"], "rare_clusters": m["rare_ids"], "cluster_sizes": m["cluster_sizes"]},
                    modeldir/"rare_cluster.joblib")

        joblib.dump({"imputer": m["iso_imputer"], "estimator": m["iso"], "threshold": m["iso_cutoff"]},
                    modeldir/"isolation_forest.joblib")

        metaout = {"folds": meta, "full_rare_clusters": m["rare_ids"].tolist(),
                   "full_cluster_sizes": m["cluster_sizes"].tolist(),
                   "full_isolation_cutoff": m["iso_cutoff"],
                   "training_does_not_use_teammate_or_v3_labels": True,
                   "elapsed_seconds": round(time.monotonic()-start, 2)}

        (out / "metadata.json").write_text(json.dumps(metaout, indent=2), encoding="utf8")

        print("Finished in", round(time.monotonic()-start), "seconds", flush=True)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)

    root = args.root
    out = root / "model_run"
    features = root / "prepared/features.npz"
    validate_paths(files={"Prepared features": features}, new={"Model output directory": out})
    out.mkdir()

    train_unsupervised(out, features)

if __name__ == "__main__":
    main()
