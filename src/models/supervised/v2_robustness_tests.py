"""Evaluate v2 episode-feature classifiers for robustness on one journey.

Paired blocked bootstrap of saved out-of-fold decisions, focal-run detection,
leave-one-positive-run-out with a four-episode buffer, and nested threshold
selection inside each expanding training block. All tests are retrospective.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from tqdm import tqdm

from core.config import configured_path, load_config
from core.validation import validate_paths
from trajectory_cleanup.cross_validation_modified import (
    bayes_score,
    matrix,
    metrics,
    models,
)

NAMES = ["categorical_naive_bayes", "random_forest", "episode_tree", "knn"]
THRESHOLDS = np.array([0.05, 0.10, 0.20, 0.30, 0.40,
                      0.50, 0.60, 0.70, 0.80, 0.90])

def predict_all(train_x, train_y, test_x):
    result = {}
    for name, model in models().items():
        model.fit(train_x, train_y)
        result[name] = model.predict_proba(
            test_x)[:, list(model.classes_).index(True)]
    result["categorical_naive_bayes"] = bayes_score(train_x, test_x, train_y)
    return result


def safe_metrics(y, pred):
    return metrics(np.asarray(y, dtype=bool), np.asarray(pred, dtype=bool))


def episode_ids(data):
    return (
        data.eci_nci.ne(data.eci_nci.shift())
        | data.network.ne(data.network.shift())
        | data.latitude.ne(data.latitude.shift())
        | data.longitude.ne(data.longitude.shift())
    ).cumsum()


def pooled_predictions(data, predictions):
    m = predictions.merge(
        data[["step", "truth_episode"]], on="step", validate="one_to_one", sort=False,
    )
    if len(m) != len(predictions) or not m.step.is_unique:
        raise ValueError("Predictions do not match truth")
    labels = data.set_index("step").loc[m.step, "suspicious"].to_numpy()
    if not np.array_equal(m.truth_v2_suspicious.to_numpy(), labels):
        raise ValueError("Predictions belong to different labels")
    return m


def block_bootstrap(predictions, iterations, seed):
    # Aggregate confusion contributions per original episode, then draw the
    # same moving blocks for every model. Sample separately within each fold.
    grouped = []
    for fold, group in predictions.groupby("fold", sort=True):
        y = group.truth_v2_suspicious.to_numpy(dtype=bool)
        values = {}
        for name in NAMES:
            p = group[name + "_suspicious"].to_numpy(dtype=bool)
            values[name] = np.column_stack((y & p, ~y & p, y & ~p, ~y & ~p)).astype(
                np.int64,
            )
        ids = group.truth_episode.to_numpy()
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        grouped.append(
            (
                fold,
                {
                    name: np.add.reduceat(v, starts, axis=0)
                    for name, v in values.items()
                },
            ),
        )
    rng = np.random.default_rng(seed)
    rows = []
    comparisons = []

    for length in (10, 25, 50):
        all_results = {name: [] for name in NAMES}
        differences = []
        for _ in range(iterations):
            totals = {name: np.zeros(4, dtype=np.int64) for name in NAMES}
            for fold, arrays in grouped:
                n = len(next(iter(arrays.values())))
                width = min(length, n)
                needed = (n + width - 1) // width
                starts = rng.integers(0, n - width + 1, size=needed)
                sampled = np.concatenate(
                    [np.arange(start, start + width) for start in starts],
                )[:n]
                for name in NAMES:
                    totals[name] += arrays[name][sampled].sum(axis=0)
            scores = {}
            for name in NAMES:
                tp, fp, fn, _tn = totals[name]
                precision = tp / (tp + fp) if tp + fp else np.nan
                recall = tp / (tp + fn) if tp + fn else np.nan
                f1 = 2 * tp / (2 * tp + fp + fn) if 2 * \
                    tp + fp + fn else np.nan
                scores[name] = (precision, recall, f1)
                all_results[name].append((precision, recall, f1))
            differences.append(
                [
                    scores["random_forest"][i] -
                    scores["categorical_naive_bayes"][i]
                    for i in range(3)
                ],
            )

        def describe(a):
            finite = a[np.isfinite(a)]
            return (
                len(finite),
                float(np.quantile(finite, 0.025)) if len(finite) else None,
                float(np.quantile(finite, 0.975)) if len(finite) else None,
            )

        for name in NAMES:
            vals = np.asarray(all_results[name])
            row = {"block_episodes": length,
                   "model": name, "iterations": iterations}
            for i, metric in enumerate(("precision", "recall", "f1")):
                valid, low, high = describe(vals[:, i])
                row.update(
                    {
                        metric + "_defined": valid,
                        metric + "_p2_5": low,
                        metric + "_p97_5": high,
                    },
                )
            rows.append(row)
        vals = np.asarray(differences)
        row = {
            "block_episodes": length,
            "comparison": "random_forest minus categorical_naive_bayes",
            "iterations": iterations,
        }
        for i, metric in enumerate(("precision", "recall", "f1")):
            valid, low, high = describe(vals[:, i])
            row.update(
                {
                    metric + "_defined": valid,
                    metric + "_p2_5": low,
                    metric + "_p97_5": high,
                },
            )
        comparisons.append(row)
        print(f"Bootstrap {length} episodes complete", flush=True)

    return pd.DataFrame(rows), pd.DataFrame(comparisons)


def positive_runs(data):
    positive = data.suspicious.to_numpy(dtype=bool)
    first = np.flatnonzero(positive & ~np.r_[False, positive[:-1]])
    last = np.flatnonzero(positive & ~np.r_[positive[1:], False])
    return list(zip(first, last))


def event_detection(data, predictions):
    bystep = predictions.set_index("step")
    rows = []

    for index, (first, last) in enumerate(positive_runs(data), 1):
        run = data.iloc[first: last + 1]
        available = run.step.isin(bystep.index)

        # Only fully out-of-fold runs are scored, rather than mixing in-sample rows.
        if not available.all():
            continue
        selected = bystep.loc[run.step]

        for name in NAMES:
            rows.append(
                {
                    "run_id": index,
                    "start_step": int(run.step.iloc[0]),
                    "end_step": int(run.step.iloc[-1]),
                    "records": len(run),
                    "model": name,
                    "detected": bool(selected[name + "_suspicious"].any()),
                    "detected_records": int(selected[name + "_suspicious"].sum()),
                },
            )
    return pd.DataFrame(rows)


def nested_thresholds(data, episode):
    ids = episode.drop_duplicates().to_numpy()
    out = []
    preds = []

    for fold, (tr_ep, te_ep) in enumerate(TimeSeriesSplit(n_splits=5).split(ids), 1):
        inner_cut = int(len(tr_ep) * 0.75)
        inner_train = np.flatnonzero(
            episode.isin(ids[tr_ep[:inner_cut]]).to_numpy())
        inner_val = np.flatnonzero(episode.isin(
            ids[tr_ep[inner_cut:]]).to_numpy())
        outer_train = np.flatnonzero(episode.isin(ids[tr_ep]).to_numpy())
        outer_test = np.flatnonzero(episode.isin(ids[te_ep]).to_numpy())

        assert inner_train[-1] < inner_val[0] and outer_train[-1] < outer_test[0]
        inner_y = data.suspicious.iloc[inner_train]
        val_y = data.suspicious.iloc[inner_val]

        if inner_y.nunique() < 2 or data.suspicious.iloc[outer_train].nunique() < 2:
            raise ValueError("Both classes required in training")

        inner_scores = predict_all(
            matrix(data.iloc[inner_train]), inner_y, matrix(
                data.iloc[inner_val]),
        )
        test_scores = predict_all(
            matrix(data.iloc[outer_train]),
            data.suspicious.iloc[outer_train],
            matrix(data.iloc[outer_test]),
        )
        block = (
            data.iloc[outer_test][["step", "suspicious"]]
            .rename(columns={"suspicious": "truth_v2_suspicious"})
            .copy()
        )
        block.insert(0, "fold", fold)

        for name in NAMES:
            candidates = []

            for threshold in THRESHOLDS:
                r = safe_metrics(val_y, inner_scores[name] >= threshold)
                candidates.append(
                    (r["f1"] if r["f1"] is not None else -1, threshold, r["TP"]),
                )
            best = max(v[0] for v in candidates)

            # No validation positives or no detected positives -> no tuning.
            if not val_y.any() or max(v[2] for v in candidates) == 0:
                chosen = 0.5
                reason = "default: no detectable validation positives"
            else:
                # Higher threshold wins F1 ties to avoid unnecessary flags.
                chosen = max(t for f, t, _ in candidates if f == best)
                reason = "highest validation F1; high-threshold tie-break"

            predicted = test_scores[name] >= chosen

            out.append(
                {
                    "fold": fold,
                    "model": name,
                    "inner_training_rows": len(inner_train),
                    "validation_rows": len(inner_val),
                    "validation_suspicious": int(val_y.sum()),
                    "selected_threshold": chosen,
                    "selection": reason,
                    **safe_metrics(data.suspicious.iloc[outer_test], predicted),
                },
            )

            block[name + "_score"] = test_scores[name]
            block[name + "_suspicious"] = predicted

        preds.append(block)
        print(f"Nested threshold fold {fold} complete", flush=True)

    return pd.DataFrame(out), pd.concat(preds, ignore_index=True)


def leave_one_out(data, episode):
    ids = episode.to_numpy()
    maxid = ids.max()
    results = []

    for run, (first, last) in enumerate(positive_runs(data), 1):
        lo = max(1, ids[first] - 4)
        hi = min(maxid, ids[last] + 4)
        # Keep features on each side separate: no artificial adjacency across removed window.
        left = data.iloc[np.flatnonzero(ids < lo)]
        right = data.iloc[np.flatnonzero(ids > hi)]
        held = data.iloc[np.flatnonzero((ids >= lo) & (ids <= hi))]
        train_parts = []
        labels = []

        for part in (left, right):
            if not part.empty:
                train_parts.append(matrix(part))
                labels.append(part.suspicious.reset_index(drop=True))

        Xtrain = pd.concat(train_parts, ignore_index=True)
        ytrain = pd.concat(labels, ignore_index=True)
        Xtest = matrix(held)
        scores = predict_all(Xtrain, ytrain, Xtest)
        focal = held.step.isin(data.iloc[first: last + 1].step).to_numpy()
        negative = ~held.suspicious.to_numpy(dtype=bool)

        for name in NAMES:
            flag = scores[name] >= 0.5
            results.append(
                {
                    "run_id": run,
                    "start_step": int(data.step.iloc[first]),
                    "end_step": int(data.step.iloc[last]),
                    "run_records": int(last - first + 1),
                    "held_window_rows": len(held),
                    "train_positive_records": int(ytrain.sum()),
                    "model": name,
                    "detected": bool((flag & focal).any()),
                    "focal_records_found": int((flag & focal).sum()),
                    "nearby_unmarked_flagged": int((flag & negative).sum()),
                    "nearby_unmarked_total": int(negative.sum()),
                },
            )

        print(f"Leave-one-run-out {run} complete", flush=True)

    return pd.DataFrame(results)

def run_robustness_tests(truth_path: Path, predictions_path: Path, output_dir: Path, *,
    bootstrap_replicates: int, seed: int, pbar=None) -> None:

    d = pd.read_csv(truth_path, low_memory=False)

    pred = pd.read_csv(predictions_path)
    d["truth_episode"] = episode_ids(d)

    pred = pooled_predictions(d, pred)
    bootstrap, diff = block_bootstrap(pred, bootstrap_replicates, seed)

    events = event_detection(d, pred)
    if pbar is not None:
        pbar.update(1)

    nested, nested_pred = nested_thresholds(d, d.truth_episode)
    if pbar is not None:
        pbar.update(1)

    leave = leave_one_out(d, d.truth_episode)
    if pbar is not None:
        pbar.update(1)

    summary = {
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "block_lengths_episodes": [10, 25, 50],
        "out_of_fold_rows": len(pred),
        "fully_scored_positive_runs": int(events.run_id.nunique()),
        "positive_runs_all": len(positive_runs(d)),
        "leave_one_run_buffer_episodes": 4,
        "threshold_grid": THRESHOLDS.tolist(),
        "threshold_selection": "training-only inner validation F1; default 0.5 if no detectable validation positives; higher threshold on ties",
        "notes": "All analyses use the same journey; retrospective features; v2 endpoint labels not independent physical truth.",
    }

    output_dir.mkdir(parents=True, exist_ok=False)

    bootstrap.to_csv(output_dir / "bootstrap_metrics.csv", index=False)
    diff.to_csv(output_dir / "bootstrap_paired_differences.csv", index=False)
    events.to_csv(output_dir / "event_detection.csv", index=False)
    nested.to_csv(output_dir / "nested_threshold_folds.csv", index=False)
    nested_pred.to_csv(output_dir / "nested_threshold_predictions.csv", index=False)
    leave.to_csv(output_dir / "leave_one_run_out.csv", index=False)

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")

    if pbar is not None:
        pbar.update(1)

    print(json.dumps(summary, indent=2))

def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("v2_model_robustness_tests.json"),
    )
    parser.add_argument("--truth", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    paths = load_config(args.config)["paths"]
    truth_path = args.truth or configured_path(paths, "truth")
    predictions_path = args.predictions or configured_path(paths, "predictions")
    output_dir = args.output_dir or configured_path(paths, "output_dir")

    validate_paths(
        files={"Truth CSV": truth_path, "Predictions CSV": predictions_path},
        new={"Robustness output directory": output_dir},
    )

    if pbar is not None:
        pbar.update(1)

    run_robustness_tests(
        truth_path, predictions_path, output_dir,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        pbar=pbar,
    )


if __name__ == "__main__":
    with tqdm(total=5, desc="v2 robustness tests", unit="stage") as pbar:
        main(pbar=pbar)
