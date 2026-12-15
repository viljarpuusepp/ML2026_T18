"""Show which of the 35 team features matter, and how many of them can be left out.

Usage:
    python feature_importance.py <checkout_of_main> <results_dir> v3
    python feature_importance.py <checkout_of_main> <results_dir> v5

Writes two tables per label version:
    importance_<version>.csv    drop in average precision when one feature group is shuffled
                                between stays (gradient boosting and random forest)
    feature_sets_<version>.csv  gradient boosting trained again with fewer or more features

Five folds hold out whole devices. Thresholds are chosen on training devices only.
v3 is scored on the direct hand labels, v5 on all records. A stay is a run of records with the
same cell, network and location; every record in it has the same 35 feature values.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from cross_reference import HOLD, truthy

ROOT, OUT, VERSION = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(ROOT / "src"))
from trajectory_cleanup.feature_builder import FeatureBuilder  # noqa: E402
from trajectory_cleanup.models import ModelTrainer  # noqa: E402

REPEATS = 5
GROUPS = {
    "Distance to neighbours": ["log_prev_center_m", "log_next_center_m"],
    "Circle gap and overlap": ["log_prev_separation_m", "log_next_separation_m", "overlap_prev", "overlap_next"],
    "Return gap": ["log_bridge_separation_m"],
    "Support from nearby stops": ["support_before", "support_after"],
    "Implied speed": ["log_prev_speed_kmh", "log_next_speed_kmh"],
    "Time gaps": ["log_prev_gap_s", "log_next_gap_s", "prev_gap_nonpositive", "next_gap_nonpositive"],
    "Length of stay": ["log_episode_size", "log_duration_s", "duration_invalid"],
    "Cell radius": ["log_radius_m"],
}
CELL_TYPE = "Indoor and cell type"              # all features that are not listed above


def load():
    builder, frames, stays, stay_of, offset = FeatureBuilder(), [], [], [], 0
    for f in sorted((ROOT / "data/labels/Labeled v5").glob("e_*/*_labeled.csv")):
        d = pd.read_csv(f, low_memory=False).assign(device=f.parent.name)
        if VERSION == "v3":
            d = d[truthy(d.v3_label_available)]
        d = d.reset_index(drop=True)
        built = builder.transform(d)
        frames.append(d)
        stays.append(built.episode)
        stay_of.append(built.row_episode + offset)
        offset += len(built.episode)
    d = pd.concat(frames, ignore_index=True)
    if VERSION == "v3":
        source = d.label_source.astype(str)
        scored = source.eq("manual_v2") | (truthy(d.v3_added_suspicious)
                                           & ~source.eq("manual_v2_duplicate_any_suspicious"))
        y = truthy(d.v3_suspicious)
    else:
        scored, y = pd.Series(True, index=d.index), truthy(d.suspicious)
    return (d.device.to_numpy(), np.vstack(stays), np.concatenate(stay_of), y.to_numpy(),
            scored.to_numpy(), list(builder.names))


device, stays, stay_of, y, scored, names = load()
GROUPS[CELL_TYPE] = [n for n in names if n not in sum(GROUPS.values(), [])]
columns = {g: [names.index(n) for n in members] for g, members in GROUPS.items()}
config = json.loads((ROOT / "configs/truth_v5.json").read_text(encoding="utf-8-sig"))
config["models"]["random_forest"]["n_jobs"] = -1
trainer = ModelTrainer(config)
folds = list(GroupKFold(5).split(y, groups=device))
scopes = {"all": scored, "excl_6621": scored & (device != HOLD)}


def suspicious(model, x):
    return model.predict_proba(x)[:, list(model.classes_).index(True)]


def importance():
    rng, rows = np.random.default_rng(42), []
    for name in ("hist_gradient_boosting", "random_forest"):
        normal = np.zeros(len(y))
        shuffled = {g: np.zeros((REPEATS, len(y))) for g in columns}
        for train, test in folds:
            model = trainer.factory.supervised(name).fit(stays[stay_of[train]], y[train])
            ids, position = np.unique(stay_of[test], return_inverse=True)
            x = stays[ids]
            normal[test] = suspicious(model, x)[position]
            for group, cols in columns.items():
                for k in range(REPEATS):
                    changed = x.copy()
                    changed[:, cols] = x[rng.permutation(len(x))][:, cols]
                    shuffled[group][k, test] = suspicious(model, changed)[position]
        for scope, m in scopes.items():
            base = average_precision_score(y[m], normal[m])
            for group in columns:
                drops = [base - average_precision_score(y[m], s[m]) for s in shuffled[group]]
                rows.append({"labels": VERSION, "model": name, "scope": scope, "group": group,
                             "average_precision": base, "drop_when_shuffled": np.mean(drops),
                             "drop_sd": np.std(drops)})
        print(name, "done", flush=True)
    return pd.DataFrame(rows)


def feature_sets():
    def without(*groups):
        left_out = sum((columns[g] for g in groups), [])
        return [j for j in range(len(names)) if j not in left_out]

    x = stays[stay_of]
    first = np.r_[True, stay_of[1:] != stay_of[:-1]]
    sets = {
        "All 35 team features": x,
        "Without return gap, cell radius, indoor and cell type": x[:, without("Return gap", "Cell radius", CELL_TYPE)],
        "Only circle gap, speed, support and length of stay": x[:, sum((columns[g] for g in (
            "Circle gap and overlap", "Support from nearby stops", "Implied speed", "Length of stay")), [])],
        "All 35 plus first record of the stay": np.column_stack([x, first]).astype(x.dtype),
    }
    rows = []
    for name, data in sets.items():
        score, remove = np.zeros(len(y)), np.zeros(len(y), bool)
        for train, test in folds:
            inner = np.zeros(len(train))
            for a, b in GroupKFold(2).split(train, groups=device[train]):
                model = trainer.factory.supervised("hist_gradient_boosting").fit(data[train[a]], y[train[a]])
                inner[b] = suspicious(model, data[train[b]])
            use = scored[train]
            threshold = trainer.best_threshold(y[train][use], inner[use], config["models"]["tree_thresholds"])
            model = trainer.factory.supervised("hist_gradient_boosting").fit(data[train], y[train])
            score[test] = suspicious(model, data[test])
            remove[test] = score[test] >= threshold
        for scope, m in scopes.items():
            tp = (remove & y & m).sum()
            rows.append({"labels": VERSION, "features": name, "count": data.shape[1], "scope": scope,
                         "average_precision": average_precision_score(y[m], score[m]),
                         "precision": tp / max((remove & m).sum(), 1), "recall": tp / (y & m).sum(),
                         "f1": 2 * tp / ((remove & m).sum() + (y & m).sum())})
        print(name, "done", flush=True)
    return pd.DataFrame(rows)


OUT.mkdir(parents=True, exist_ok=True)
for title, table in (("importance", importance()), ("feature_sets", feature_sets())):
    table.to_csv(OUT / f"{title}_{VERSION}.csv", index=False)
    print(table.round(3).to_string(index=False), flush=True)
