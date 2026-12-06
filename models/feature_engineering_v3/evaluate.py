"""Test feature groups on devices the model never saw (Truth v3 hand labels).

Usage:
    python evaluate.py <features.pkl> <results_dir>

- 5 outer folds hold out whole devices, balanced by suspicious count.
- Thresholds are chosen on inner folds of the training devices only.
- Training and scoring use direct hand labels only, so Truth v1 fill-in labels
  cannot inflate the score of anything.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

SEED = 42
GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
HOLD = "e_6621_SC_1_128"


def make_folds(data, k=5):
    pos = data.groupby("traj").y.sum().sort_values(ascending=False)
    load = np.zeros(k)
    fold = {}
    for t, n in pos.items():
        i = int(np.argmin(load))
        fold[t] = i
        load[i] += n + 1
    return data.traj.map(fold).to_numpy()


def model(kind):
    if kind == "tree":
        return DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=SEED)
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=40,
                                          max_bins=64, early_stopping=False, random_state=SEED)


def device_weights(y, groups):
    """Every device counts equally and both classes count equally inside a device.

    Without this, e_6621 (77% of the hand-labelled suspicious records) decides the tree.
    """
    frame = pd.DataFrame({"y": y, "g": groups})
    weight = 1.0 / frame.groupby(["g", "y"]).y.transform("size").to_numpy()
    return weight / weight.mean()


def f1(y, flag, weight=None):
    weight = np.ones(len(y)) if weight is None else weight
    tp = weight[flag & y].sum()
    return 2 * tp / max(weight[flag].sum() + weight[y].sum(), 1e-9)


def best_threshold(kind, X, y, groups):
    scores = np.zeros(len(y))
    weight = device_weights(y, groups)
    for tr, va in GroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(X, y, groups):
        fit_weight = device_weights(y[tr], groups[tr])
        scores[va] = model(kind).fit(X[tr], y[tr], sample_weight=fit_weight).predict_proba(X[va])[:, 1]
    return float(GRID[np.argmax([f1(y, scores >= t, weight) for t in GRID])])


def counts(y, flag):
    tp, fp, fn = int(np.sum(flag & y)), int(np.sum(flag & ~y)), int(np.sum(~flag & y))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return tp, fp, fn, p, r, (2 * p * r / (p + r) if p + r else 0.0)


def events(frame, flag):
    total = found = alerts = hits = 0
    for _, idx in frame.groupby("traj", sort=False).indices.items():
        y, f = frame.y.to_numpy()[idx], flag[idx]
        run = np.cumsum(np.r_[True, y[1:] != y[:-1]])
        for r in np.unique(run[y]):
            total += 1
            found += f[run == r].any()
        run = np.cumsum(np.r_[True, f[1:] != f[:-1]])
        for r in np.unique(run[f]):
            alerts += 1
            hits += y[run == r].any()
    return total, int(found), alerts, int(hits)


def summarize(name, frame, flag, rng):
    y = frame.y.to_numpy()
    tp, fp, fn, p, r, score = counts(y, flag)
    other = frame.traj.ne(HOLD).to_numpy()
    _, _, _, p2, r2, f2 = counts(y[other], flag[other])
    per = {t: counts(y[i], flag[i]) for t, i in frame.groupby("traj", sort=False).indices.items()}
    keep = [v[5] for t, v in per.items() if (y[frame.traj.eq(t).to_numpy()]).sum() >= 20]
    arr = np.array([v[:3] for v in per.values()])
    boot = []
    for _ in range(2000):
        s = arr[rng.integers(0, len(arr), len(arr))].sum(axis=0)
        boot.append(2 * s[0] / max(2 * s[0] + s[1] + s[2], 1))
    ev, found, alerts, hits = events(frame, flag)
    return {"method": name, "TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": r, "f1": score,
            "f1_ci_low": np.percentile(boot, 2.5), "f1_ci_high": np.percentile(boot, 97.5),
            "precision_excl_6621": p2, "recall_excl_6621": r2, "f1_excl_6621": f2,
            "median_device_f1": float(np.median(keep)), "events": ev, "events_found": found,
            "event_recall": found / max(ev, 1), "alerts": alerts,
            "alert_precision": hits / max(alerts, 1), "flagged_share": float(flag.mean())}


def main():
    data = pd.read_pickle(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    frame = data[data.direct_manual].reset_index(drop=True)
    cats = [c for c in frame.columns if c.startswith("cat_")]
    dummies = pd.get_dummies(frame[cats], prefix=[c[4:] for c in cats], prefix_sep="=", dtype=np.float32)
    dummies.columns = ["a_" + c for c in dummies.columns]
    # Raw per-day cell counts let a tree memorise one device's long blocks, so they are not model inputs.
    memorising = {"b_log_cell_rows_day", "b_cell_share_day", "d_log_cell_visits", "d_cell_visit_share"}
    numeric = [c for c in frame.columns if c[:2] in ("a_", "b_", "c_", "d_", "e_") and c not in memorising]
    X = pd.concat([frame[numeric].astype(np.float32), dummies], axis=1)
    pick = lambda *p: [c for c in X.columns if c[:2] in p]
    sets = {
        "1 own values only": pick("a_"),
        "2 own + time windows (no sorting)": pick("a_", "b_"),
        "3 own + windows + previous records (sorted)": pick("a_", "b_", "c_"),
        "4 team episode features (offline)": pick("e_"),
        "5 team + new excursion features (offline)": pick("e_", "d_"),
        "6 all features (offline)": pick("a_", "b_", "c_", "d_", "e_"),
    }
    y = frame.y.to_numpy()
    groups = frame.traj.to_numpy()
    folds = make_folds(frame)
    rng = np.random.default_rng(SEED)
    rows, flags, thresholds = [], {}, {}
    for col, label in [("base_reachu", "Reach-U current filter"), ("base_truth_v1", "Truth v1 rules"),
                       ("base_old_rule_b", "Old rule B, unchanged (group by second)"),
                       ("base_old_rule_c", "Old rule C, unchanged (previous record)")]:
        flags[label] = frame[col].to_numpy()
        rows.append(summarize(label, frame, flags[label], rng))
    # One-line rules with no training and no tuned threshold.
    rules = {
        "Rule: no overlap with previous record (sorted)": frame.c_log_sep_prev1.fillna(0).to_numpy() > 0,
        "Rule: episode overlaps neither neighbour (offline)":
            frame.e_overlap_prev.eq(0).to_numpy() & frame.e_overlap_next.eq(0).to_numpy(),
        "Rule: outside own radius of 10 s median (no sorting)": frame.b_log_sep_10s.fillna(0).to_numpy() > 0,
        "Rule: outside own radius of 60 s median (no sorting)": frame.b_log_sep_60s.fillna(0).to_numpy() > 0,
    }
    for label, flag in rules.items():
        flags[label] = flag
        rows.append(summarize(label, frame, flag, rng))
    for set_name, cols in sets.items():
        M = X[cols].to_numpy(dtype=np.float32)
        for kind in ("tree", "boosting"):
            flag = np.zeros(len(y), dtype=bool)
            used = []
            for k in range(5):
                tr, te = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
                t = best_threshold(kind, M[tr], y[tr], groups[tr])
                fit_weight = device_weights(y[tr], groups[tr])
                flag[te] = model(kind).fit(M[tr], y[tr], sample_weight=fit_weight).predict_proba(M[te])[:, 1] >= t
                used.append(t)
            name = f"{set_name} [{'small tree' if kind == 'tree' else 'boosting'}]"
            flags[name], thresholds[name] = flag, used
            rows.append(summarize(name, frame, flag, rng))
            print(f"{name}: F1 {rows[-1]['f1']:.3f} P {rows[-1]['precision']:.3f} R {rows[-1]['recall']:.3f} "
                  f"| excl 6621 F1 {rows[-1]['f1_excl_6621']:.3f} | thresholds {used}", flush=True)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    per = []
    for name, flag in flags.items():
        for t, i in frame.groupby("traj", sort=False).indices.items():
            tp, fp, fn, p, r, score = counts(y[i], flag[i])
            per.append({"method": name, "device": t, "TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": r, "f1": score})
    pd.DataFrame(per).to_csv(out / "per_device.csv", index=False)
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=1), encoding="utf-8")
    with (out / "final_rules.txt").open("w", encoding="utf-8") as fh:
        for set_name in list(sets)[:3] + [list(sets)[4]]:
            tree = model("tree").fit(X[sets[set_name]].to_numpy(dtype=np.float32), y,
                                     sample_weight=device_weights(y, groups))
            fh.write(f"=== {set_name} (fitted on all devices, for reading only; scores come from held-out folds)\n")
            fh.write(export_text(tree, feature_names=sets[set_name], show_weights=True) + "\n")
    full = sets["6 all features (offline)"]
    tree = model("tree").fit(X[full].to_numpy(dtype=np.float32), y, sample_weight=device_weights(y, groups))
    pd.Series(tree.feature_importances_, index=full).sort_values(ascending=False).head(25).to_csv(out / "tree_importance.csv")
    print("done", flush=True)


if __name__ == "__main__":
    main()
