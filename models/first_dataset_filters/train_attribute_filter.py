"""
Attribute-based filter model (Team 18, Reach-U trajectory data)
Author: Ibrahim Alibayov - feature engineering & rule-based baseline

Goal
----
Reach-U's main task: find a simple filter (SQL WHERE clause) that removes
unrealistic-movement records WITHOUT needing the data to be sorted by time.

This script:
  1. Loads the agreed labels (ground truth v1, column `suspicious`).
  2. Builds features that a database can compute on UNSORTED data:
       A. the record's own network attributes (server, message, APN, ...)
       B. per-second aggregates (GROUP BY second, no ORDER BY needed)
       C. cell geometry (outer radius, sector width)
     It deliberately does NOT use the distance/speed/episode columns that
     the labelling script used - those would leak the label.
  3. Compares three feature sets (A, A+B, A+B+C) with the same Decision Tree.
     Depth, threshold AND the feature set are chosen on a validation block
     taken from the training period only - the test period is never used
     for choosing.
  4. Compares the chosen model with rule-based baselines on the held-out test
     period (same chronological 70/30 split as the ground-truth script).
  5. Writes metrics, feature importances, the tree as text/PNG and the
     tree converted to an SQL WHERE clause into artifacts/reruns/first_dataset_filters/results/.

Run from the repository root:
    pip install -e ".[plots]"
    python models/first_dataset_filters/train_attribute_filter.py
"""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             average_precision_score)

RANDOM_STATE = 42
REPO = Path(__file__).resolve().parents[2]
LABELS = REPO / "outputs" / "v1_original" / "trajectory_results_network_accuracy" / "labeled_trajectory.csv"
DEFAULT_OUTPUT = REPO / "artifacts" / "reruns" / "first_dataset_filters" / "results"

# Only original Reach-U columns are allowed in. Everything the labelling
# script derived (episodes, separations, speeds, returns ...) stays out.
RAW_COLS = [
    "step", "rat_id", "eci_nci", "network", "timestamp", "geometry_type",
    "start_angle", "end_angle", "outer_radius", "cell_updated_flag",
    "device_interface_type", "server", "application_name", "message_name",
    "apn_name",
]
TARGET = "suspicious"
CATEGORICAL = [
    "network", "geometry_type", "cell_updated_flag", "device_interface_type",
    "server", "application_name", "message_name", "apn_name",
]
PER_SECOND = ["rows_in_sec", "cells_in_sec", "networks_in_sec", "cell_share_in_sec"]
GEOMETRY = ["outer_radius", "sector_width", "rat_network_mismatch"]

SPLIT_FRACTION = 0.70   # same as the ground-truth script (test starts at step 11113)
VALID_FRACTION = 0.25   # last 25% of the training block is used for tuning


# ---------------------------------------------------------------- data
def load() -> pd.DataFrame:
    df = pd.read_csv(LABELS, usecols=RAW_COLS + [TARGET], low_memory=False)
    assert df.step.is_unique, "step must identify each record"
    df[TARGET] = df[TARGET].astype(str).str.lower().eq("true")
    df["timestamp"] = pd.to_datetime(df.timestamp)
    return df.sort_values("step").reset_index(drop=True)


# ---------------------------------------------------------------- features
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features that need no time ordering. All are reproducible in SQL."""
    f = pd.DataFrame(index=df.index)

    # C. Cell geometry
    f["outer_radius"] = df.outer_radius
    width = (df.end_angle - df.start_angle) % 360
    f["sector_width"] = np.where(df.geometry_type.eq("CIRCLE"), 360, width)
    f["rat_network_mismatch"] = (
        ~(((df.rat_id == 23) & (df.network == "5G")) | ((df.rat_id == 6) & (df.network == "4G")))
    ).astype(int)

    # B. Per-second aggregates: GROUP BY (device, second) - order-free.
    #    (single device in this sample; add device_id to the keys later)
    sec = df.timestamp.dt.floor("s")
    g = df.groupby(sec)
    f["rows_in_sec"] = g.step.transform("size")
    f["cells_in_sec"] = g.eci_nci.transform("nunique")
    f["networks_in_sec"] = g.network.transform("nunique")
    cell_rows = df.groupby([sec, df.eci_nci]).step.transform("size")
    f["cell_share_in_sec"] = cell_rows / f.rows_in_sec

    # A. Categorical attributes -> one 0/1 column per value ("server=E-AMF1").
    #    Missing is its own category because blank flags carry meaning.
    cats = df[CATEGORICAL].copy()
    cats["cell_updated_flag"] = cats.cell_updated_flag.map(
        lambda v: "missing" if pd.isna(v) else str(int(v)))
    cats = cats.fillna("missing").astype(str)
    dummies = pd.get_dummies(cats, prefix_sep="=", dtype=int)
    return pd.concat([f, dummies], axis=1)


def feature_sets(X: pd.DataFrame) -> dict:
    attrs = [c for c in X.columns if "=" in c]
    return {
        "A: network attributes": attrs,
        "B: attributes + per-second": attrs + PER_SECOND,
        "C: attributes + per-second + geometry": attrs + PER_SECOND + GEOMETRY,
    }


# ---------------------------------------------------------------- evaluation
def evaluate(name, remove, y, timestamps):
    """remove = boolean mask of rows the method would delete."""
    remove = np.asarray(remove, dtype=bool)
    y = np.asarray(y, dtype=bool)
    kept = pd.Series(~remove)
    cov1 = kept.groupby(timestamps.dt.floor("s").values).any().mean()
    cov10 = kept.groupby(timestamps.dt.floor("10s").values).any().mean()
    return {
        "method": name,
        "rows_removed": int(remove.sum()),
        "pct_rows_removed": round(100 * remove.mean(), 1),
        "suspicious_removed": int((remove & y).sum()),
        "suspicious_total": int(y.sum()),
        "normal_removed": int((remove & ~y).sum()),
        "precision": round(precision_score(y, remove, zero_division=0), 3),
        "recall": round(recall_score(y, remove, zero_division=0), 3),
        "f1": round(f1_score(y, remove, zero_division=0), 3),
        "pct_seconds_kept": round(100 * cov1, 1),
        "pct_10s_windows_kept": round(100 * cov10, 1),
    }


def baselines(df):
    """Rule-based baselines expressed as 'rows to remove'."""
    keep_existing = df.cell_updated_flag.isna() & df.apn_name.fillna("").ne("ims")
    return {
        "Baseline 0: remove nothing": np.zeros(len(df), bool),
        "Baseline 1: existing filter (keep flag IS NULL AND apn<>'ims')": ~keep_existing.values,
        "Baseline 2: best searched rule (server='E-AMF1')": df.server.eq("E-AMF1").values,
    }


# ---------------------------------------------------------------- model
def make_tree(depth):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=30,
                                  class_weight="balanced", random_state=RANDOM_STATE)


def tune(X_tr, y_tr):
    """Pick depth + threshold on the last part of the TRAINING period only."""
    v = int(len(X_tr) * (1 - VALID_FRACTION))
    best = (-1.0, None, None)
    for depth in [2, 3, 4]:
        clf = make_tree(depth).fit(X_tr.iloc[:v], y_tr[:v])
        proba = clf.predict_proba(X_tr.iloc[v:])[:, 1]
        for thr in np.round(np.arange(0.30, 0.95, 0.05), 2):
            score = f1_score(y_tr[v:], proba >= thr, zero_division=0)
            if score > best[0]:
                best = (score, depth, float(thr))
    return best


# ---------------------------------------------------------------- tree -> SQL
def tree_to_sql(clf, feature_names, threshold):
    """Every path ending in a 'remove' leaf becomes one AND-group."""
    t = clf.tree_
    values = t.value[:, 0, :]
    remove_leaf = values[:, 1] / values.sum(axis=1) >= threshold
    paths = []

    def cond(feat, thr, left):
        if "=" in feat:  # one-hot column (0/1), split at 0.5
            col, val = feat.split("=", 1)
            if val == "missing":
                return f"{col} IS NOT NULL" if left else f"{col} IS NULL"
            return f"({col} IS NULL OR {col} <> '{val}')" if left else f"{col} = '{val}'"
        return f"{feat} <= {thr:.3f}" if left else f"{feat} > {thr:.3f}"

    def walk(node, conds):
        if t.children_left[node] == -1:
            if remove_leaf[node]:
                paths.append(conds)
            return
        feat = feature_names[t.feature[node]]
        walk(t.children_left[node], conds + [cond(feat, t.threshold[node], True)])
        walk(t.children_right[node], conds + [cond(feat, t.threshold[node], False)])

    walk(0, [])
    if not paths:
        return "-- the tree removes nothing"
    header = ("-- Rows matching this condition are REMOVED.\n"
              "-- Per-second columns (rows_in_sec, cells_in_sec, networks_in_sec,\n"
              "-- cell_share_in_sec), if used, come from window functions\n"
              "-- PARTITION BY device_id, TIMESTAMP_TRUNC(timestamp, SECOND) - no ORDER BY.\n")
    return header + "WHERE\n  " + "\nOR ".join("(" + "\n     AND ".join(p) + ")" for p in paths) + "\n"


# ---------------------------------------------------------------- main
def main(argv=None):
    from core.validation import require_writable_run
    from trajectory_cleanup.output_paths import available_output_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output directory; an existing directory gets a timestamped sibling.")
    args = parser.parse_args(argv)
    out = available_output_path(require_writable_run(args.output))
    out.mkdir(parents=True, exist_ok=False)
    df = load()
    X = build_features(df)
    y = df[TARGET].values

    split = int(len(df) * SPLIT_FRACTION)
    y_train, y_test = y[:split], y[split:]
    test_df = df.iloc[split:].reset_index(drop=True)
    ts = test_df.timestamp
    print(f"train rows {split} (suspicious {y_train.sum()}), "
          f"test rows {len(df) - split} (suspicious {y_test.sum()}), "
          f"test starts at step {df.step.iloc[split]}")

    # 1. Feature-set comparison. Selection uses validation F1 only;
    #    test numbers are reported for transparency, never used to choose.
    ablation, fitted = [], {}
    for name, cols in feature_sets(X).items():
        val_f1, depth, thr = tune(X[cols].iloc[:split], y_train)
        clf = make_tree(depth).fit(X[cols].iloc[:split], y_train)
        proba = clf.predict_proba(X[cols].iloc[split:])[:, 1]
        row = evaluate(name, proba >= thr, y_test, ts)
        row.update(validation_f1=round(val_f1, 3), max_depth=depth, threshold=thr,
                   test_pr_auc=round(average_precision_score(y_test, proba), 3))
        ablation.append(row)
        fitted[name] = (val_f1, cols, clf, depth, thr, proba)
    abl = pd.DataFrame(ablation)
    abl.to_csv(out / "feature_set_comparison.csv", index=False)

    chosen = max(fitted, key=lambda k: fitted[k][0])
    _, cols, clf, depth, thr, proba_test = fitted[chosen]
    print(f"chosen feature set (by validation F1): {chosen}; depth={depth}, threshold={thr}")

    # 2. Chosen model vs rule-based baselines on the same test rows
    rows = [evaluate(n, m, y_test, ts) for n, m in baselines(test_df).items()]
    rows.append(evaluate(f"Model: Decision Tree [{chosen}]", proba_test >= thr, y_test, ts))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics_test.csv", index=False)

    # 3. Interpretability outputs
    imp = pd.Series(clf.feature_importances_, index=cols).sort_values(ascending=False)
    imp[imp > 0].round(4).to_csv(out / "feature_importance.csv", header=["importance"])
    (out / "tree_rules.txt").write_text(
        export_text(clf, feature_names=list(cols), show_weights=True))
    (out / "sql_filter.sql").write_text(tree_to_sql(clf, list(cols), thr))

    plt.figure(figsize=(18, 8))
    plot_tree(clf, feature_names=list(cols), class_names=["keep", "suspicious"],
              filled=True, rounded=True, fontsize=9, proportion=True)
    plt.title(f"Decision tree - {chosen} (remove if P(suspicious) >= {thr})")
    plt.tight_layout()
    plt.savefig(out / "decision_tree.png", dpi=120)
    plt.close()

    (out / "run_summary.json").write_text(json.dumps({
        "labels": "ground truth v1 (labeled_trajectory.csv, column suspicious)",
        "train_rows": split, "test_rows": len(df) - split,
        "test_starts_at_step": int(df.step.iloc[split]),
        "chosen_feature_set": chosen, "max_depth": depth, "threshold": thr,
        "n_features": len(cols), "random_state": RANDOM_STATE,
    }, indent=2))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print("\nFeature-set comparison (test period):")
    print(abl[["method", "validation_f1", "max_depth", "threshold", "test_pr_auc",
               "rows_removed", "precision", "recall", "f1"]].to_string(index=False))
    print("\nModel vs baselines (test period):")
    print(metrics.to_string(index=False))
    print("\nFeature importance:")
    print(imp[imp > 0].round(3).to_string())
    print(f"\nOutputs written to {out}")


if __name__ == "__main__":
    main()
