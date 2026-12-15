"""Full 23-trajectory Truth v3 comparison with the 36-feature supervised input.

Use the historical v3 ensemble run to validate source steps and baseline labels.
Optionally reuse the independently reproduced 36-feature HGB run. Output is
separate from historical experiments; completed method checkpoints permit resume.
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from core.paths import PROJECT_ROOT
from core.validation import require_writable_run
from trajectory_cleanup.feature_builder import FeatureBuilder
from trajectory_cleanup.models import ModelTrainer

SUPERVISED = ("knn", "random_forest", "hist_gradient_boosting")
METHODS = (
    "rare_cluster", "isolation_forest", *SUPERVISED,
    "either_model", "both_models", "truth_v1", "reachu",
)
SCOPES = ("out_of_fold", "full_fit")


def truthy(series):
    return series.astype(str).str.lower().eq("true")


def prepare(repo, original):
    """Build features only from raw measurements, matching historical v3 steps."""
    manifest = json.loads((original / "prepared/manifest.json").read_text(encoding="utf-8-sig"))
    boundaries = manifest["boundaries"]
    builder = FeatureBuilder()
    matrices, clean, ep_ids, firsts, groups, steps, labels, manual, audit = (
        [], [], [], [], [], [], [], [], []
    )
    offset = 0
    files = sorted((repo / "data/labels/Labeled v5").glob("e_*/*_labeled.csv"))
    if len(files) != 23 or len(boundaries) != 23:
        raise ValueError("Expected 23 trajectories")
    for path, boundary in zip(files, boundaries, strict=True):
        name = path.parent.name
        if name != boundary["trajectory_id"]:
            raise ValueError(f"Trajectory mismatch: {name}")
        d = pd.read_csv(path, low_memory=False).assign(device=name)
        d = d.loc[truthy(d.v3_label_available)].reset_index(drop=True)
        built = builder.transform(d)
        first = np.r_[True, built.row_episode[1:] != built.row_episode[:-1]]
        source = d.label_source.astype(str)
        hand = source.eq("manual_v2") | (
            truthy(d.v3_added_suspicious) & ~source.eq("manual_v2_duplicate_any_suspicious")
        )
        matrices.append(built.episode)
        clean.append(built.isolation)
        ep_ids.append(built.row_episode + offset)
        firsts.append(first)
        groups.append(np.repeat(name, len(d)))
        steps.append(d.step.to_numpy())
        labels.append(truthy(d.v3_suspicious).to_numpy())
        manual.append(hand.to_numpy())
        audit.append({"trajectory": name, "rows": len(d), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        offset += len(built.episode)
        print(f"Prepared {name}: {len(d):,} rows, {len(built.episode):,} episodes", flush=True)

    episode = np.vstack(matrices)
    isolation = np.vstack(clean)
    row_ep, first, group, step, y, hand = map(
        np.concatenate, (ep_ids, firsts, groups, steps, labels, manual)
    )
    x = np.column_stack((episode[row_ep], first)).astype(episode.dtype)
    with np.load(original / "prepared/data.npz") as ref:
        assert np.array_equal(step, ref["row_step"])
        assert np.array_equal(y, ref["truth"].astype(bool))
        assert np.array_equal(hand, ref["manual"].astype(bool))
        rules = {method: ref[method].astype(bool) for method in ("truth_v1", "reachu")}
    assert x.shape == (449045, 36) and hand.sum() == 362608 and (hand & y).sum() == 7156
    assert y.sum() == 10095
    return dict(
        x=x, episode=episode, isolation=isolation, row_ep=row_ep, first=first,
        group=group, step=step, y=y, manual=hand, boundaries=boundaries,
        features=[*builder.names, "is_first_record_of_episode"],
        iso_features=builder.isolation_names, rules=rules, audit=audit,
    )


def fit(trainer, method, data, rows):
    return trainer.factory.supervised(method).fit(data["x"][rows], data["y"][rows])


def predict(model, data, rows, batch):
    """Score each distinct episode/first-record query once, preserving row weights in fit."""
    keys = data["row_ep"][rows] * 2 + data["first"][rows]
    _, positions, inverse = np.unique(keys, return_index=True, return_inverse=True)
    queries = rows[positions]
    scores = np.empty(len(queries), dtype=float)
    positive = list(model.classes_).index(True)
    for start in range(0, len(queries), batch):
        end = min(start + batch, len(queries))
        scores[start:end] = model.predict_proba(data["x"][queries[start:end]])[:, positive]
    return scores[inverse]


def tune(trainer, method, data, train, config):
    inner = np.full(len(train), np.nan)
    for k, (a, b) in enumerate(GroupKFold(2).split(train, groups=data["group"][train]), 1):
        print(f"  {method}: inner {k}/2 ({len(a):,} fit, {len(b):,} validation)", flush=True)
        model = fit(trainer, method, data, train[a])
        inner[b] = predict(model, data, train[b], config["training"]["batch_size"])
    assert np.isfinite(inner).all()
    m = data["manual"][train]
    candidates = config["models"]["knn"]["thresholds"] if method == "knn" else config["models"]["tree_thresholds"]
    return trainer.best_threshold(data["y"][train][m], inner[m], candidates)


def save_method(root, method, **arrays):
    checkpoint = root / "model_run" / f"{method}_predictions.npz"
    temporary = NamedTemporaryFile(dir=checkpoint.parent, suffix=".tmp", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            np.savez_compressed(temporary, **arrays)
        temporary_path.replace(checkpoint)
    finally:
        temporary_path.unlink(missing_ok=True)


def supervised(trainer, method, data, folds, root, config):
    start = time.monotonic()
    n = len(data["y"])
    oof, thresholds = np.full(n, np.nan), np.full(n, np.nan)
    for k, (train, test) in enumerate(folds, 1):
        threshold = tune(trainer, method, data, train, config)
        model = fit(trainer, method, data, train)
        oof[test] = predict(model, data, test, config["training"]["batch_size"])
        thresholds[test] = threshold
        print(f"{method} fold {k}: threshold {threshold:.3f}, {time.monotonic()-start:.0f}s", flush=True)
        np.savez_compressed(root / "model_run" / f"{method}_fold_{k}.npz", test=test,
                            score=oof[test], threshold=threshold)
    assert np.isfinite(oof).all() and np.isfinite(thresholds).all()
    all_rows = np.arange(n)
    cutoff = tune(trainer, method, data, all_rows, config)
    model = fit(trainer, method, data, all_rows)
    full = predict(model, data, all_rows, config["training"]["batch_size"])
    joblib.dump({"pipeline": model, "threshold": cutoff, "features": data["features"]},
                root / "model_run/models" / f"{method}.joblib", compress=3)
    save_method(root, method, oof_score=oof, oof_threshold=thresholds, oof=oof >= thresholds,
                full_score=full, full_threshold=np.full(n, cutoff), full=full >= cutoff)
    print(f"Completed {method}: {time.monotonic()-start:.0f}s", flush=True)


def reuse_hgb(root, previous, data, fold, config):
    meta = json.loads((previous / "metadata.json").read_text(encoding="utf-8"))
    previous_config = meta["config"]
    if (meta["feature_names"] != data["features"]
            or previous_config["models"] != config["models"]
            or previous_config["training"]["seed"] != config["training"]["seed"]):
        raise ValueError("HGB configuration or feature definition differs")
    audit = pd.read_csv(previous / "input_audit.csv")
    assert audit.sha256.tolist() == [row["sha256"] for row in data["audit"]]
    arrays = {}
    for scope, prefix in zip(SCOPES, ("oof", "full")):
        with np.load(previous / f"{scope}_predictions.npz") as a:
            assert np.array_equal(a["trajectory"], data["group"])
            assert np.array_equal(a["step"], data["step"])
            if prefix == "oof":
                assert np.array_equal(a["fold"], fold)
            arrays[prefix] = a["suspicious"].astype(bool)
            arrays[prefix+"_score"] = a["model_score"]
            arrays[prefix+"_threshold"] = a["threshold"]
            assert np.array_equal(arrays[prefix], arrays[prefix+"_score"] >= arrays[prefix+"_threshold"])
    shutil.copy2(previous / "models/hist_gradient_boosting.joblib",
                 root / "model_run/models/hist_gradient_boosting.joblib")
    save_method(root, "hist_gradient_boosting", **arrays)
    print("Reused and checked exact 36-feature HGB predictions, folds, input hashes and model.", flush=True)


def fit_unsupervised(trainer, data, train):
    episodes = np.unique(data["row_ep"][train])
    return trainer.fit_unsupervised(data["episode"], data["isolation"], episodes)


def unsupervised(trainer, data, folds, root):
    n = len(data["y"])
    results = {
        "rare_cluster": {"oof": np.zeros(n, bool), "oof_cluster": np.zeros(n, int)},
        "isolation_forest": {"oof": np.zeros(n, bool), "oof_score": np.full(n, np.nan),
                             "oof_threshold": np.full(n, np.nan)},
    }
    details = []
    for k, (train, test) in enumerate([*folds, (np.arange(n), np.arange(n))], 1):
        bundle = fit_unsupervised(trainer, data, train)
        prefix = "oof" if k <= len(folds) else "full"
        eps, inverse = np.unique(data["row_ep"][test], return_inverse=True)
        cluster = bundle["rare"].predict(data["episode"][eps])[inverse]
        scores = (-bundle["isolation"].score_samples(data["isolation"][eps]))[inverse]
        rare_ids = bundle["rare_ids"]
        cutoff = bundle["isolation_cutoff"]
        for name, variables in (
            ("rare_cluster", {"": np.isin(cluster, rare_ids), "_cluster": cluster}),
            ("isolation_forest", {"": scores >= cutoff, "_score": scores,
                                  "_threshold": np.full(len(test), cutoff)}),
        ):
            for suffix, values in variables.items():
                key = prefix + suffix
                if prefix == "full":
                    results[name][key] = values
                else:
                    results[name][key][test] = values
        details.append({"scope": prefix, "fold": k if prefix == "oof" else None,
                        "rare_cluster_ids": rare_ids.tolist(), "isolation_threshold": cutoff})
        if prefix == "full":
            for name, payload in (
                ("rare_cluster", {"pipeline": bundle["rare"], "rare_clusters": rare_ids, "features": data["features"][:-1]}),
                ("isolation_forest", {"pipeline": bundle["isolation"], "threshold": cutoff, "features": data["iso_features"]}),
            ):
                joblib.dump(payload, root / "model_run/models" / f"{name}.joblib", compress=3)
        print(f"Unsupervised {prefix} {k}: rare clusters {rare_ids.tolist()}, isolation cutoff {cutoff:.5f}", flush=True)
    for name, arrays in results.items():
        save_method(root, name, **arrays)
    (root / "model_run/unsupervised_metadata.json").write_text(json.dumps(details, indent=2), encoding="utf-8")


def metrics(y, flags, scores=None):
    tp, fp, fn, tn = (int(v.sum()) for v in (y & flags, ~y & flags, y & ~flags, ~y & ~flags))
    div = lambda a, b: a / b if b else np.nan
    return dict(
        records=len(y), TP=tp, FP=fp, FN=fn, TN=tn, precision=div(tp,tp+fp),
        recall=div(tp,tp+fn), f1=div(2*tp,2*tp+fp+fn), accuracy=div(tp+tn,len(y)),
        retained=tn+fn, retention=div(tn+fn,len(y)),
        roc_auc=roc_auc_score(y,scores) if scores is not None and y.any() and (~y).any() else np.nan,
        average_precision=average_precision_score(y,scores) if scores is not None and y.any() else np.nan,
    )


def read_decisions(root, data):
    decisions = {scope: {} for scope in SCOPES}
    for method in ("rare_cluster", "isolation_forest", *SUPERVISED):
        with np.load(root / "model_run" / f"{method}_predictions.npz") as a:
            for scope, prefix in zip(SCOPES, ("oof", "full")):
                variables = {"flags": a[prefix].astype(bool)}
                for suffix in ("score", "threshold", "cluster"):
                    if prefix+"_"+suffix in a.files:
                        variables[suffix] = a[prefix+"_"+suffix]
                assert len(variables["flags"]) == len(data["y"])
                decisions[scope][method] = variables
    for scope in SCOPES:
        d = decisions[scope]
        d["either_model"] = {"flags": d["random_forest"]["flags"] | d["hist_gradient_boosting"]["flags"]}
        d["both_models"] = {"flags": d["random_forest"]["flags"] & d["hist_gradient_boosting"]["flags"]}
        for method, flags in data["rules"].items():
            d[method] = {"flags": flags}
    return decisions


def export(root, original, data, fold, decisions, hgb_run):
    """Export complete row-level partitions and comparison files into a fresh results dir."""
    out = root / "results"
    if out.exists():
        raise FileExistsError("Results already exist; specify a new output.")
    out.mkdir()
    (out / "comparison").mkdir()
    y, hand = data["y"], data["manual"]
    all_rows = np.ones(len(y), bool)
    aggregate, by_trajectory, coverage = [], [], []
    for scope, methods in decisions.items():
        for method, values in methods.items():
            flags, scores = values["flags"], values.get("score")
            for population, m in (("all_labels", all_rows), ("direct_manual", hand)):
                aggregate.append(dict(scope=scope, method=method, population=population, **metrics(y[m], flags[m], scores[m] if scores is not None else None)))
                if scope == "out_of_fold":
                    for k in sorted(set(fold)):
                        m2 = m & (fold == k)
                        aggregate.append(dict(scope=scope, method=method, population=population, fold=k,
                                              **metrics(y[m2], flags[m2], scores[m2] if scores is not None else None)))
    pd.DataFrame(aggregate).to_csv(out / "agreement_metrics.csv", index=False)

    for b in data["boundaries"]:
        name, a, z = b["trajectory_id"], b["row_start"], b["row_end"]
        raw = pd.read_csv(original / "dataset/sources" / f"{name}.csv", low_memory=False)
        assert np.array_equal(raw.step.to_numpy(), data["step"][a:z])
        assert np.array_equal(truthy(raw.suspicious).to_numpy(), y[a:z])
        base = raw.copy()
        base["reference_suspicious"] = y[a:z]
        base["reference_direct_manual"] = hand[a:z]
        base["is_first_record_of_episode"] = data["first"][a:z]
        comparison = raw[["step", "timestamp", "latitude", "longitude"]].copy()
        ts = pd.to_datetime(raw.timestamp, errors="coerce", format="mixed", utc=True)
        bins = {sec: ts.dt.floor(f"{sec}s") for sec in (10, 900)}
        for scope, methods in decisions.items():
            target = out / scope / name
            target.mkdir(parents=True)
            prefix = "oof" if scope == "out_of_fold" else "full"
            for method in METHODS:
                values = methods[method]
                flags = values["flags"][a:z]
                score = values.get("score")
                comparison[f"{prefix}_{method}_suspicious"] = flags
                frame = base.copy()
                frame["suspicious"] = flags
                frame["model_suspicious"] = flags
                frame["prediction_scope"] = scope
                if scope == "out_of_fold":
                    frame["evaluation_fold"] = fold[a:z]
                for key, field in (("score", "model_score"), ("threshold", "decision_threshold"), ("cluster", "cluster_id")):
                    if key in values:
                        frame[field] = values[key][a:z]
                for suffix, m in (
                    ("labeled", np.ones(z-a,bool)), ("retained", ~flags), ("suspicious", flags),
                    ("false_positive_manual", flags & ~y[a:z] & hand[a:z]),
                    ("false_negative_manual", ~flags & y[a:z] & hand[a:z]),
                ):
                    path = target / f"{method}_{suffix}.csv"
                    if method == "hist_gradient_boosting" and hgb_run is not None:
                        shutil.copy2(hgb_run / "results" / scope / name / path.name, path)
                    else:
                        frame.loc[m].to_csv(path, index=False)
                    checked = pd.read_csv(path, usecols=["step", "suspicious"])
                    assert np.array_equal(checked.step.to_numpy(), raw.step.to_numpy()[m])
                    assert np.array_equal(checked.suspicious.to_numpy(dtype=bool), flags[m])
                for population, m in (("all_labels", np.ones(z-a,bool)), ("direct_manual", hand[a:z])):
                    by_trajectory.append(dict(scope=scope, trajectory=name, method=method, population=population,
                                              **metrics(y[a:z][m],flags[m],score[a:z][m] if score is not None else None)))
                for sec, binned in bins.items():
                    coverage.append(dict(scope=scope, trajectory=name, method=method, window_seconds=sec,
                                         occupied=binned.nunique(), retained=binned[~flags].nunique(),
                                         empty_after_filter=binned.nunique()-binned[~flags].nunique(),
                                         invalid_timestamps=int(binned.isna().sum())))
            print(f"Exported {scope} {name}: {len(METHODS)} methods", flush=True)
        comparison.to_csv(out / "comparison" / f"{name}_comparison.csv", index=False)
    pd.DataFrame(by_trajectory).to_csv(out / "metrics_by_trajectory.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
    for scope, prefix in zip(SCOPES, ("oof","full")):
        np.savez_compressed(root/"model_run"/f"{scope}_predictions.npz",
                            step=data["step"], trajectory=data["group"], fold=fold,
                            **{name:v["flags"] for name,v in decisions[scope].items()},
                            **{name+"_score":v["score"] for name,v in decisions[scope].items() if "score" in v})


def report(root, *, hgb_reused):
    m = pd.read_csv(root/"results/agreement_metrics.csv")
    c = pd.read_csv(root/"results/coverage.csv")
    manual = m[(m.scope=="out_of_fold") & (m.population=="direct_manual") & m.fold.isna()]
    full = m[(m.scope=="out_of_fold") & (m.population=="all_labels") & m.fold.isna()]
    rows = []
    for method in METHODS:
        a, b = manual[manual.method==method].iloc[0], full[full.method==method].iloc[0]
        cov = c[(c.scope=="out_of_fold") & (c.method==method)].groupby("window_seconds")[["occupied","retained"]].sum()
        fmt = lambda v: f"{100*v:.2f}%" if pd.notna(v) else "N/A"
        rows.append(f"| {method} | {fmt(a.precision)} | {fmt(a.recall)} | {fmt(a.f1)} | {a.TP:,} | {a.FP:,} | {a.FN:,} | {a.TN:,} | {a.roc_auc:.3f} | {b.retained:,} | {fmt(b.retention)} | {fmt(cov.loc[10,'retained']/cov.loc[10,'occupied'])} | {fmt(cov.loc[900,'retained']/cov.loc[900,'occupied'])} |")
    hgb_provenance = (
        "HGB results were reused after checking features, model settings, seed, input hashes, steps and folds."
        if hgb_reused else "HGB was fitted as part of this run."
    )
    summary = f"""# Truth v3 comparison — selected 36-feature supervised input

23 newer trajectories and 449,045 application-filtered records; 362,608 direct manual labels (7,156 suspicious). The first dataset is excluded. KNN, RF and HGB use 36 record features; rare cluster uses 35 episode features and clean Isolation Forest eight. Rule baselines use the historical v3 decisions. {hgb_provenance} All other fitted methods use the same five group folds.

## Held-out comparison

Precision, recall, F1, counts and AUC use direct manual reference decisions. Retained records and coverage use all 449,045 input records. Undefined AUC is shown as nan (no continuous score). The thresholds are tuned only in training groups. Feature selection used these same trajectories; this is not an independent external test of the chosen feature set.

| Method | Precision | Recall | F1 | TP | FP | FN | TN | ROC AUC | Retained | Retention | 10s coverage | 15min coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""+ "\n".join(rows)+"""

## Files

- `results/out_of_fold/<trajectory>/` and `results/full_fit/<trajectory>/`: labeled, retained, suspicious and manual FP/FN CSVs for all nine methods. Full-fit decisions are in-sample; use held-out outputs for comparison.
- `results/comparison/<trajectory>_comparison.csv`: per-method flags for Trace, including the five original filter keys and four tree/ensemble keys.
- `results/agreement_metrics.csv`: all-label and manual confusion counts, F1, retention, AUC and AP (aggregate and outer folds).
- `results/metrics_by_trajectory.csv`, `results/coverage.csv`: trajectory-level diagnostics.
- `model_run/models/`, `model_run/*_predictions.npz`: full-fit model bundles, exact decisions and scores. Thresholds are recorded in method-specific NPZs.
- `metadata.json`, `input_audit.csv`: settings and provenance. See the repository model guide for feature and model explanations.

No model output is verified physical truth. Coverage counts originally occupied timestamp bins only.
"""
    (root/"SUMMARY.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=PROJECT_ROOT)
    p.add_argument("--original-run", type=Path, required=True)
    p.add_argument("--hgb-run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    root = require_writable_run(args.output.resolve())
    root.mkdir(parents=True, exist_ok=args.resume)
    (root/"model_run/models").mkdir(parents=True, exist_ok=args.resume)
    config = json.loads((args.repo/"configs/truth_v5.json").read_text(encoding="utf-8-sig"))
    data = prepare(args.repo, args.original_run)
    audit = pd.DataFrame(data["audit"])
    if args.resume and (root / "input_audit.csv").exists():
        pd.testing.assert_frame_equal(audit, pd.read_csv(root / "input_audit.csv"))
    audit.to_csv(root / "input_audit.csv", index=False)
    folds = list(GroupKFold(5).split(data["y"], groups=data["group"]))
    fold = np.zeros(len(data["y"]), dtype=np.int8)
    for k, (train,test) in enumerate(folds,1):
        assert not set(data["group"][train]) & set(data["group"][test])
        fold[test] = k
    assert (fold > 0).all()
    metadata = {"features":data["features"],"iso_features":data["iso_features"],"config":config,
                "sklearn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__,
                "original_run":str(args.original_run),"hgb_run":str(args.hgb_run),
                "folds":[{"fold":k,"test_trajectories":sorted(set(data["group"][t]))} for k,(_,t) in enumerate(folds,1)]}
    metadata_path = root / "metadata.json"
    if args.resume and metadata_path.exists():
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved != metadata:
            raise ValueError("Cannot resume a run with different configuration, source or folds")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    trainer = ModelTrainer(config)
    exists = lambda name: (root/"model_run"/f"{name}_predictions.npz").is_file()
    with threadpool_limits(limits=config["training"]["threads"]):
        if not exists("hist_gradient_boosting"):
            if args.hgb_run:
                reuse_hgb(root,args.hgb_run,data,fold,config)
            else:
                supervised(trainer,"hist_gradient_boosting",data,folds,root,config)
        if not (exists("rare_cluster") and exists("isolation_forest")):
            unsupervised(trainer,data,folds,root)
        for method in ("random_forest","knn"):
            if not exists(method):
                supervised(trainer,method,data,folds,root,config)
    decisions = read_decisions(root,data)
    export(root,args.original_run,data,fold,decisions,args.hgb_run)
    report(root, hgb_reused=args.hgb_run is not None)


if __name__ == "__main__":
    main()
