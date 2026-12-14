"""Fit balanced ensembles with nested trajectory-grouped cross-validation."""
import argparse
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

#from core.paths import ARTIFACTS_DIR, DATA_DIR
from core.validation import validate_paths

THRESHOLDS = np.arange(0.025, 1.0, 0.025)
METHODS = ["random_forest", "hist_gradient_boosting"]

def make_model(name):
    if name == "random_forest":
        model = RandomForestClassifier(n_estimators=60, max_depth=18, min_samples_leaf=10,
                                       max_features="sqrt", class_weight="balanced_subsample", n_jobs=4, random_state=42)
    elif name == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(max_iter=100, learning_rate=.07, max_leaf_nodes=31, min_samples_leaf=20,
                                               l2_regularization=1, early_stopping=False, class_weight="balanced", random_state=42)
    else:
        raise ValueError(name)
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)), ("model", model)])


def fit(name, x, row_ep, rows, y):
    model = make_model(name)
    model.fit(x[row_ep[rows]], y[rows])
    return model


def score(model, x, row_ep, rows):
    eps, inverse = np.unique(row_ep[rows], return_inverse=True)
    out = np.empty(len(eps), float)
    for a in range(0, len(eps), 4096):
        out[a:a+4096] = model.predict_proba(x[eps[a:a+4096]],
                                            )[:, list(model.classes_).index(True)]
    return out[inverse]


def choose(y, p, manual):
    if not manual.any() or not y[manual].any():
        raise ValueError(
            "Inner validation has no V5 positive examples for threshold selection")
    y = y[manual]
    p = p[manual]
    out = []
    for t in THRESHOLDS:
        flag = p >= t
        tp = int((y & flag).sum())
        fp = int((~y & flag).sum())
        fn = int((y & ~flag).sum())
        den = 2*tp+fp+fn
        out.append((2*tp/den if den else 0, float(t)))
    return max(out)[1]


def tune(name, x, row_ep, groups, train, y, manual):
    prob = np.full(len(train), np.nan)
    for k, (a, b) in enumerate(GroupKFold(n_splits=2).split(train, groups=groups[train]), 1):
        fitrows = train[a]
        valrows = train[b]
        assert not set(groups[fitrows]) & set(groups[valrows])
        print(
            f"  {name} inner {k}/2: fitting {len(fitrows):,}; validating {len(valrows):,}", flush=True)
        model = fit(name, x, row_ep, fitrows, y)
        prob[b] = score(model, x, row_ep, valrows)
        del model
        gc.collect()
    if not np.isfinite(prob).all():
        raise ValueError("Missing inner scores")
    return choose(y[train], prob, manual[train])


def train_ensembles(output, features):

    z = np.load(features)
    x = z["episode_x"]
    x[~np.isfinite(x)] = np.nan
    row_ep = z["row_episode"]
    groups = z["row_group"]
    y = z["truth"].astype(bool)
    manual = np.ones(len(y), dtype=bool)
    allrows = np.arange(len(y))
    fold = np.zeros(len(y), np.int8)
    scores = {name: np.full(len(y), np.nan, dtype=np.float32)
              for name in METHODS}
    flags = {name: np.zeros(len(y), bool) for name in METHODS}
    meta = []

    start = time.monotonic()
    with threadpool_limits(limits=4):
        for fi, (train, test) in enumerate(GroupKFold(n_splits=5).split(allrows, groups=groups), 1):
            assert not set(groups[train]) & set(groups[test])
            print(
                f"Fold {fi}/5: train {len(train):,}, held out {len(test):,}", flush=True)
            details = {"fold": fi, "training_groups": np.unique(groups[train]).tolist(
            ), "test_groups": np.unique(groups[test]).tolist(), "thresholds": {}}
            for name in METHODS:
                threshold = tune(name, x, row_ep, groups, train, y, manual)
                details["thresholds"][name] = threshold
                print(
                    f"  {name} threshold {threshold:.3f}; fitting outer model", flush=True)
                model = fit(name, x, row_ep, train, y)
                scores[name][test] = score(model, x, row_ep, test)
                flags[name][test] = scores[name][test] >= threshold
                del model
                gc.collect()
            fold[test] = fi
            meta.append(details)

            np.savez(output/f"fold_{fi}.npz", test=test, **{name: flags[name][test] for name in METHODS}, **{
                     name+"_score": scores[name][test] for name in METHODS})
            print(f"  elapsed {time.monotonic()-start:.0f}s", flush=True)

        assert (fold > 0).all() and all(np.isfinite(scores[n]).all() for n in METHODS)

        np.savez(output/"oof_predictions.npz", fold=fold,
                truth_v1=z["truth_v1"], reachu=z["reachu"],
                **flags, **{name+"_score": scores[name] for name in METHODS})

        (output / "models").mkdir() # TODO: why is this inside the loop?

        full = {"truth_v1": z["truth_v1"], "reachu": z["reachu"]}
        full_thresholds = {}

        for name in METHODS:
            threshold = choose(y, scores[name], manual)
            full_thresholds[name] = threshold
            print(
                f"Full-data fit {name}, threshold {threshold:.3f}", flush=True)
            model = fit(name, x, row_ep, allrows, y)
            prob = score(model, x, row_ep, allrows)
            full[name] = prob >= threshold
            full[name+"_score"] = prob.astype(np.float32)
            joblib.dump({"pipeline": model, "threshold": threshold,
                        "features": "prepared/manifest.json"}, output/"models"/f"{name}.joblib", compress=3)
            del model
            gc.collect()

        np.savez(output/"full_fit_predictions.npz", **full)
        (output/"metadata.json").write_text(json.dumps({"folds": meta, "full_thresholds": full_thresholds, "seed": 42, "selection": "F1 on v5 union labels in training-only grouped inner folds",
                                                        "training": "V5 union reference including v4 pattern-derived labels and v3 decisions", "elapsed_seconds": round(time.monotonic()-start, 2)}, indent=2), encoding="utf8")
        print("Finished", round(time.monotonic()-start), "seconds", flush=True)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)

    root = args.root
    output = root / "ensemble_run"
    features = root / "prepared/features.npz"
    validate_paths(files={"Prepared features": features}, new={"Ensemble output directory": output})
    output.mkdir()

    train_ensembles(output, features)

if __name__ == "__main__":
    main()
