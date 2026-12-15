"""
Context-feature filter model on ground truth v2 (Team 18, Reach-U trajectory data)
Author: Ibrahim Alibayov - feature engineering & rule-based baseline

Why this script exists
----------------------
The first model (train_attribute_filter.py) used only a record's own columns
and was trained on ground truth v1. Ground truth v2 is labelled by hand and the
first model does not find those records. Following the instructor's advice,
this script adds CONTEXT features and compares three feature sets with the
same small Decision Tree:

  A. single row      - the record's own network attributes (as before)
  B. no sorting      - A + features from GROUP BY time bucket (1 s and 10 s).
                       A database can compute them on unsorted data.
  C. sorted          - A + features from the previous 1-3 records
                       (distance, time gap, speed). Needs ORDER BY timestamp.

Labels are used only to train and to score. Features never read the label.

Evaluation
----------
  1. Chronological 70/30 split (test starts at step 11113, as before).
  2. Leave-one-day-out cross-validation, because v2 has only 16 suspicious
     records in the training period and 55 in the test period.

Tree settings are fixed in advance (not tuned): with 16 positive training rows
there is not enough data to tune anything honestly.

Run from the repository root:
    pip install -e ".[plots]"
    python models/first_dataset_filters/train_context_filter.py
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
from sklearn.metrics import precision_score, recall_score, f1_score

RANDOM_STATE = 42
REPO = Path(__file__).resolve().parents[2]
LABELS = REPO / "data" / "labels" / "GTruth_v2_manual" / "Labeled" / "ground_truth_v2_labeled.csv"
RARE_CLUSTER = REPO / "artifacts" / "originals" / "Unsupervised models" / "rare_cluster_results" / "cluster_labeled.csv"
DEFAULT_OUTPUT = REPO / "artifacts" / "reruns" / "first_dataset_filters" / "results_v2"

RAW_COLS = [
    "step", "eci_nci", "network", "timestamp", "latitude", "longitude",
    "geometry_type", "cell_updated_flag", "device_interface_type", "server",
    "application_name", "message_name", "apn_name",
]
TARGET = "suspicious"
CATEGORICAL = [
    "network", "geometry_type", "cell_updated_flag", "device_interface_type",
    "server", "application_name", "message_name", "apn_name",
]
NO_SORT = [
    "rows_in_sec", "cells_in_sec", "networks_in_sec", "cell_share_in_sec",
    "dist_to_sec_median_m", "spread_in_sec_m",
    "cells_in_10s", "cell_share_in_10s", "dist_to_10s_median_m",
]
SORTED = [
    "dist_prev_m", "dist_prev2_m", "dist_prev3_m", "min_dist_prev3_m",
    "gap_prev_s", "speed_prev_kmh", "same_cell_prev", "network_changed_prev",
]

SPLIT_FRACTION = 0.70   # test starts at step 11113, same as the first model
MAX_DEPTH = 3           # fixed in advance, see module docstring
MIN_LEAF = 5
THRESHOLD = 0.5         # remove a record when at least half of the training rows in its leaf are suspicious
MIN_GAP_S = 0.001       # avoids dividing by zero for records with the same timestamp
MAX_SPEED_KMH = 1e7
EARTH_RADIUS_M = 6371000.0


# ---------------------------------------------------------------- data
def load() -> pd.DataFrame:
    df = pd.read_csv(LABELS, usecols=RAW_COLS + [TARGET], low_memory=False)
    assert df.step.is_unique, "step must identify each record"
    df[TARGET] = df[TARGET].astype(str).str.lower().eq("true")
    df["timestamp"] = pd.to_datetime(df.timestamp)
    df = df.sort_values("step").reset_index(drop=True)
    assert df.timestamp.is_monotonic_increasing, "file order must follow time"
    # An "event" = a run of consecutive labelled records (one visible glitch).
    run_start = df[TARGET] & ~(df[TARGET].shift(1, fill_value=False))
    df["event_id"] = np.where(df[TARGET], run_start.cumsum(), 0)
    return df


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(v) for v in (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ---------------------------------------------------------------- features
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)

    # B. No sorting: GROUP BY time bucket (add device_id to the keys for many devices).
    for tag, freq in (("sec", "s"), ("10s", "10s")):
        bucket = df.timestamp.dt.floor(freq)
        g = df.groupby(bucket)
        rows = g.step.transform("size")
        cell_rows = df.groupby([bucket, df.eci_nci]).step.transform("size")
        dist = haversine_m(df.latitude, df.longitude,
                           g.latitude.transform("median"), g.longitude.transform("median"))
        f[f"cells_in_{tag}"] = g.eci_nci.transform("nunique")
        f[f"cell_share_in_{tag}"] = cell_rows / rows
        f[f"dist_to_{tag}_median_m"] = dist
        if tag == "sec":
            f["rows_in_sec"] = rows
            f["networks_in_sec"] = g.network.transform("nunique")
            f["spread_in_sec_m"] = dist.groupby(bucket).transform("max")

    # C. Sorted: previous 1-3 records in time order (no future records).
    d = {k: haversine_m(df.latitude, df.longitude,
                        df.latitude.shift(k), df.longitude.shift(k)).fillna(0)
         for k in (1, 2, 3)}
    f["dist_prev_m"], f["dist_prev2_m"], f["dist_prev3_m"] = d[1], d[2], d[3]
    f["min_dist_prev3_m"] = np.minimum(np.minimum(d[1], d[2]), d[3])
    f["gap_prev_s"] = df.timestamp.diff().dt.total_seconds().fillna(0)
    f["speed_prev_kmh"] = np.minimum(
        f.dist_prev_m / np.maximum(f.gap_prev_s, MIN_GAP_S) * 3.6, MAX_SPEED_KMH)
    f["same_cell_prev"] = df.eci_nci.eq(df.eci_nci.shift(1)).astype(int)
    f["network_changed_prev"] = (df.network.ne(df.network.shift(1))
                                 & df.network.shift(1).notna()).astype(int)

    # A. Single-row attributes -> one 0/1 column per value. Missing = own category.
    cats = df[CATEGORICAL].copy()
    cats["cell_updated_flag"] = cats.cell_updated_flag.map(
        lambda v: "missing" if pd.isna(v) else str(int(v)))
    cats = cats.fillna("missing").astype(str)
    dummies = pd.get_dummies(cats, prefix_sep="=", dtype=int)
    return pd.concat([f, dummies], axis=1)


def feature_sets(X: pd.DataFrame) -> dict:
    attrs = [c for c in X.columns if "=" in c]
    return {
        "A": ("A: single row (attributes only)", attrs),
        "B": ("B: no sorting (attributes + time-bucket)", attrs + NO_SORT),
        "C": ("C: sorted (attributes + previous records)", attrs + SORTED),
    }


# ---------------------------------------------------------------- evaluation
def evaluate(name, remove, df):
    """remove = boolean mask of rows the method would delete; df = the scored rows."""
    remove = np.asarray(remove, dtype=bool)
    y = df[TARGET].values
    kept = pd.Series(~remove)
    cov1 = kept.groupby(df.timestamp.dt.floor("s").values).any().mean()
    cov10 = kept.groupby(df.timestamp.dt.floor("10s").values).any().mean()
    events = df.event_id.values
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
        "events_caught": int(len(set(events[remove & y]))),
        "events_total": int(len(set(events[y]))),
        "pct_seconds_kept": round(100 * cov1, 1),
        "pct_10s_windows_kept": round(100 * cov10, 1),
    }


def baselines(df):
    """Reference methods expressed as 'rows to remove'. None of them is fitted here."""
    keep_existing = df.cell_updated_flag.isna() & df.apn_name.fillna("").ne("ims")
    app = df.application_name
    v1_tree = ((df.server.eq("E-AMF1") & (app.isna() | app.ne("S1-AP")))
               | (app.eq("S1-AP") & df.device_interface_type.eq("N1")))
    out = {
        "Baseline 0: remove nothing": np.zeros(len(df), bool),
        "Baseline 1: existing filter (keep flag IS NULL AND apn<>'ims')": ~keep_existing.values,
        "Baseline 2: first model (tree trained on ground truth v1)": v1_tree.values,
    }
    if RARE_CLUSTER.exists():
        rc = pd.read_csv(RARE_CLUSTER, usecols=["step", "cluster_suspicious"], low_memory=False)
        flag = rc.set_index("step").cluster_suspicious.astype(str).str.lower().eq("true")
        out["Reference: rare clusters (unsupervised, uses future records)"] = (
            df.step.map(flag).fillna(False).astype(bool).values)
    return out


# ---------------------------------------------------------------- model
def make_tree():
    return DecisionTreeClassifier(max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF,
                                  random_state=RANDOM_STATE)


def predict_remove(clf, X):
    return clf.predict_proba(X)[:, list(clf.classes_).index(True)] >= THRESHOLD


def day_folds(df):
    """One fold per calendar day; a tiny last day is merged into the day before."""
    day = df.timestamp.dt.date
    sizes = day.value_counts().sort_index()
    mapping, prev = {}, None
    for d, n in sizes.items():
        mapping[d] = prev if (n < 500 and prev is not None) else d
        prev = mapping[d]
    return day.map(mapping)


# ---------------------------------------------------------------- tree -> SQL
def hav_sql(lat1, lon1, lat2, lon2):
    return (f"2 * {EARTH_RADIUS_M:.0f} * asin(sqrt(least(1, "
            f"power(sin(radians({lat2} - {lat1}) / 2), 2) + cos(radians({lat1})) * "
            f"cos(radians({lat2})) * power(sin(radians({lon2} - {lon1}) / 2), 2))))")


SQL_NO_SORT = f"""WITH base AS (
  SELECT e.*,
         floor(extract(epoch FROM "timestamp"))      AS sec_id,
         floor(extract(epoch FROM "timestamp") / 10) AS ten_id
  FROM events e
),
sec_stats AS (
  SELECT sec_id, count(*) AS rows_in_sec, count(DISTINCT eci_nci) AS cells_in_sec,
         count(DISTINCT network) AS networks_in_sec,
         percentile_cont(0.5) WITHIN GROUP (ORDER BY latitude)  AS med_lat,
         percentile_cont(0.5) WITHIN GROUP (ORDER BY longitude) AS med_lon
  FROM base GROUP BY sec_id
),
sec_cell AS (
  SELECT sec_id, eci_nci, count(*) AS cell_rows FROM base GROUP BY sec_id, eci_nci
),
ten_stats AS (
  SELECT ten_id, count(*) AS rows_in_10s, count(DISTINCT eci_nci) AS cells_in_10s,
         percentile_cont(0.5) WITHIN GROUP (ORDER BY latitude)  AS med_lat10,
         percentile_cont(0.5) WITHIN GROUP (ORDER BY longitude) AS med_lon10
  FROM base GROUP BY ten_id
),
ten_cell AS (
  SELECT ten_id, eci_nci, count(*) AS cell_rows10 FROM base GROUP BY ten_id, eci_nci
),
joined AS (
  SELECT b.*, s.rows_in_sec, s.cells_in_sec, s.networks_in_sec,
         sc.cell_rows * 1.0 / s.rows_in_sec AS cell_share_in_sec,
         {hav_sql('b.latitude', 'b.longitude', 's.med_lat', 's.med_lon')} AS dist_to_sec_median_m,
         t.cells_in_10s,
         tc.cell_rows10 * 1.0 / t.rows_in_10s AS cell_share_in_10s,
         {hav_sql('b.latitude', 'b.longitude', 't.med_lat10', 't.med_lon10')} AS dist_to_10s_median_m
  FROM base b
  JOIN sec_stats s  ON s.sec_id = b.sec_id
  JOIN sec_cell  sc ON sc.sec_id = b.sec_id AND sc.eci_nci = b.eci_nci
  JOIN ten_stats t  ON t.ten_id = b.ten_id
  JOIN ten_cell  tc ON tc.ten_id = b.ten_id AND tc.eci_nci = b.eci_nci
),
features AS (
  SELECT j.*, max(dist_to_sec_median_m) OVER (PARTITION BY sec_id) AS spread_in_sec_m
  FROM joined j
)
"""

SQL_SORTED = f"""WITH lagged AS (
  SELECT e.*,
         lag(latitude, 1)  OVER w AS lat1, lag(longitude, 1) OVER w AS lon1,
         lag(latitude, 2)  OVER w AS lat2, lag(longitude, 2) OVER w AS lon2,
         lag(latitude, 3)  OVER w AS lat3, lag(longitude, 3) OVER w AS lon3,
         lag("timestamp")  OVER w AS ts1,
         lag(eci_nci)      OVER w AS cell1,
         lag(network)      OVER w AS net1
  FROM events e
  WINDOW w AS (ORDER BY "timestamp", step)
),
dist AS (
  SELECT l.*,
         -- CASE, not coalesce: least(1, NULL) returns 1, so the distance would not be NULL
         CASE WHEN lat1 IS NULL THEN 0 ELSE {hav_sql('latitude', 'longitude', 'lat1', 'lon1')} END AS dist_prev_m,
         CASE WHEN lat2 IS NULL THEN 0 ELSE {hav_sql('latitude', 'longitude', 'lat2', 'lon2')} END AS dist_prev2_m,
         CASE WHEN lat3 IS NULL THEN 0 ELSE {hav_sql('latitude', 'longitude', 'lat3', 'lon3')} END AS dist_prev3_m,
         coalesce(extract(epoch FROM "timestamp") - extract(epoch FROM ts1), 0) AS gap_prev_s,
         CASE WHEN eci_nci = cell1 THEN 1 ELSE 0 END AS same_cell_prev,
         CASE WHEN network <> net1 THEN 1 ELSE 0 END AS network_changed_prev
  FROM lagged l
),
features AS (
  SELECT d.*,
         least(dist_prev_m, dist_prev2_m, dist_prev3_m) AS min_dist_prev3_m,
         least(dist_prev_m / greatest(gap_prev_s, {MIN_GAP_S}) * 3.6, {MAX_SPEED_KMH:.0f}) AS speed_prev_kmh
  FROM dist d
)
"""

SQL_HEADER = {
    "A": ("-- Feature set A: single-row attributes. No sorting, no grouping.\n", "", "events"),
    "B": ("-- Feature set B: time-bucket features. GROUP BY only, no ORDER BY on the table.\n"
          "-- One device in this sample: add device_id to every GROUP BY / PARTITION BY / JOIN.\n",
          SQL_NO_SORT, "features"),
    "C": ("-- Feature set C: previous-record features. Needs ORDER BY timestamp.\n"
          "-- `step` only breaks ties between equal timestamps (use any unique id).\n"
          "-- One device in this sample: add PARTITION BY device_id to the window.\n",
          SQL_SORTED, "features"),
}


def tree_to_sql(clf, feature_names, key):
    """Every path that ends in a 'remove' leaf becomes one AND-group."""
    t = clf.tree_
    values = t.value[:, 0, :]
    pos = list(clf.classes_).index(True) if True in clf.classes_ else None
    paths = []

    def cond(feat, thr, left):
        if "=" in feat:  # one-hot column (0/1), split at 0.5
            col, val = feat.split("=", 1)
            if val == "missing":
                return f"{col} IS NOT NULL" if left else f"{col} IS NULL"
            lit = val if col == "cell_updated_flag" else f"'{val}'"
            return f"({col} IS NULL OR {col} <> {lit})" if left else f"{col} = {lit}"
        return f"{feat} <= {thr:.3f}" if left else f"{feat} > {thr:.3f}"

    def all_remove(node):
        """True when every leaf under this node is a 'remove' leaf."""
        if t.children_left[node] == -1:
            return pos is not None and values[node, pos] / values[node].sum() >= THRESHOLD
        return all_remove(t.children_left[node]) and all_remove(t.children_right[node])

    def walk(node, conds):
        if all_remove(node):          # whole branch is removed: no need to split further
            paths.append(conds or ["TRUE"])
            return
        if t.children_left[node] == -1:
            return
        feat = feature_names[t.feature[node]]
        walk(t.children_left[node], conds + [cond(feat, t.threshold[node], True)])
        walk(t.children_right[node], conds + [cond(feat, t.threshold[node], False)])

    walk(0, [])
    comment, cte, source = SQL_HEADER[key]
    where = ("\n   OR ".join("(" + "\n       AND ".join(p) + ")" for p in paths)
             if paths else "FALSE  -- this tree removes nothing")
    return (f"{comment}-- PostgreSQL syntax. Table name `events` is a placeholder.\n"
            "-- This query returns the rows the filter REMOVES.\n"
            "-- For the cleaned data use: WHERE NOT ( ...same condition... )\n"
            f"{cte}SELECT *\nFROM {source}\nWHERE {where}\n;\n")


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
    sets = feature_sets(X)

    split = int(len(df) * SPLIT_FRACTION)
    train_df, test_df = df.iloc[:split], df.iloc[split:].reset_index(drop=True)
    y_train = y[:split]
    print(f"train rows {split} (suspicious {y_train.sum()}, events {train_df.event_id[y_train].nunique()}), "
          f"test rows {len(df) - split} (suspicious {y[split:].sum()}, "
          f"events {test_df.event_id[test_df[TARGET]].nunique()}), "
          f"test starts at step {df.step.iloc[split]}")

    # 1. Chronological split: fit on the first 70%, score on the last 30%.
    test_rows = [evaluate(n, m, test_df) for n, m in baselines(test_df).items()]
    preds = pd.DataFrame({"step": df.step, "suspicious_v2": y,
                          "part": np.where(df.index < split, "train", "test")})
    importance, fitted = [], {}
    for key, (name, cols) in sets.items():
        clf = make_tree().fit(X[cols].iloc[:split], y_train)
        remove_all = predict_remove(clf, X[cols])
        preds[f"remove_{key}"] = remove_all
        test_rows.append(evaluate(f"Model {name}", remove_all[split:], test_df))
        fitted[key] = (name, cols, clf)
        imp = pd.Series(clf.feature_importances_, index=cols)
        importance += [{"feature_set": key, "feature": f, "importance": round(v, 4)}
                       for f, v in imp[imp > 0].sort_values(ascending=False).items()]
    metrics_test = pd.DataFrame(test_rows)
    metrics_test.to_csv(out / "metrics_test.csv", index=False)
    pd.DataFrame(importance).to_csv(out / "feature_importance.csv", index=False)
    preds.to_csv(out / "predictions.csv", index=False)

    # 2. Leave-one-day-out: every day is scored by a tree that never saw that day.
    fold = day_folds(df)
    cv_rows = [evaluate(n, m, df) for n, m in baselines(df).items()]
    per_day = []
    for key, (name, cols) in sets.items():
        oof = np.zeros(len(df), bool)
        for d in sorted(fold.unique()):
            te = (fold == d).values
            oof[te] = predict_remove(make_tree().fit(X.loc[~te, cols], y[~te]), X.loc[te, cols])
            r = evaluate(name, oof[te], df[te].reset_index(drop=True))
            per_day.append({"day": str(d), "feature_set": key,
                            **{k: r[k] for k in ("rows_removed", "suspicious_removed",
                                                 "suspicious_total", "normal_removed")}})
        cv_rows.append(evaluate(f"Model {name}", oof, df))
    metrics_cv = pd.DataFrame(cv_rows)
    metrics_cv.to_csv(out / "metrics_cv_by_day.csv", index=False)
    pd.DataFrame(per_day).to_csv(out / "cv_per_day.csv", index=False)

    # 3. Interpretability outputs for the trees fitted on the training period
    for key, (name, cols, clf) in fitted.items():
        (out / f"tree_rules_{key}.txt").write_text(
            export_text(clf, feature_names=list(cols), show_weights=True))
        (out / f"sql_filter_{key}.sql").write_text(tree_to_sql(clf, list(cols), key))
        plt.figure(figsize=(18, 8))
        plot_tree(clf, feature_names=list(cols), class_names=["keep", "suspicious"],
                  filled=True, rounded=True, fontsize=9)
        plt.title(f"Decision tree - {name} (trained on ground truth v2, first 70%)")
        plt.tight_layout()
        plt.savefig(out / f"decision_tree_{key}.png", dpi=120)
        plt.close()

    events = df[df[TARGET]].groupby("event_id").step.agg(["min", "size"])
    (out / "run_summary.json").write_text(json.dumps({
        "labels": "ground truth v2 (GTruth_v2_manual/ground_truth_v2_labeled.csv, column suspicious)",
        "rows": len(df), "suspicious_rows": int(y.sum()), "suspicious_events": int(len(events)),
        "largest_event_rows": int(events["size"].max()),
        "largest_event_first_step": int(events["min"][events["size"].idxmax()]),
        "train_rows": split, "train_suspicious": int(y_train.sum()),
        "test_rows": len(df) - split, "test_suspicious": int(y[split:].sum()),
        "test_starts_at_step": int(df.step.iloc[split]),
        "cv_folds": sorted(str(d) for d in fold.unique()),
        "max_depth": MAX_DEPTH, "min_samples_leaf": MIN_LEAF, "threshold": THRESHOLD,
        "class_weight": None, "random_state": RANDOM_STATE,
        "n_features": {k: len(c) for k, (_, c) in sets.items()},
    }, indent=2))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    show = ["method", "rows_removed", "suspicious_removed", "normal_removed",
            "precision", "recall", "f1", "events_caught", "events_total", "pct_seconds_kept"]
    print("\nTest period (last 30%):")
    print(metrics_test[show].to_string(index=False))
    print("\nLeave-one-day-out (all rows, each scored by a tree that did not see its day):")
    print(metrics_cv[show].to_string(index=False))
    for key, (name, cols, clf) in fitted.items():
        print(f"\n--- {name}\n{export_text(clf, feature_names=list(cols), show_weights=True)}")
    print(f"Outputs written to {out}")


if __name__ == "__main__":
    main()
