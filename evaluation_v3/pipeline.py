"""Reusable pipeline: features -> fit/threshold -> save bundle -> predict on new trajectories.

  python pipeline.py fit  <labeled_dir> <bundle.joblib>
  python pipeline.py predict <bundle.joblib> <trajectory.csv> <out_dir>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from episode_features import FEATURES, episode_features, distance

SEED = 42
ISO = ["prev_log_center_distance_m", "prev_log_gap_s", "prev_nonpositive_gap", "next_log_center_distance_m",
       "next_log_gap_s", "next_nonpositive_gap", "log_episode_rows", "log_episode_duration_s"]
REQUIRED = ["step", "timestamp", "eci_nci", "network", "latitude", "longitude", "outer_radius"]
PGRID = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
RGRID = -np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.15])
IQ = [0.80, 0.90, 0.95, 0.98, 0.99, 0.995]
PRIMARY = "random_forest"


def iso_feats(e):
    o = pd.DataFrame(index=e.index)
    for side, off in (("prev", 1), ("next", -1)):
        other = e.shift(off)
        d = distance(e.lat, e.lon, other.lat, other.lon)
        g = (e.start - other.end if side == "prev" else other.start - e.end).dt.total_seconds()
        o[f"{side}_log_center_distance_m"] = np.log1p(d)
        o[f"{side}_log_gap_s"] = np.log1p(g.clip(lower=0))
        o[f"{side}_nonpositive_gap"] = (g <= 0).astype(int)
    o["log_episode_rows"] = np.log1p(e["size"])
    o["log_episode_duration_s"] = np.log1p((e.end - e.start).dt.total_seconds().clip(lower=0))
    return o[ISO]


def featurize(df):
    """One trajectory (kept whole) -> record->episode index, episode feature matrices."""
    miss = [c for c in REQUIRED if c not in df.columns]
    if miss:
        raise ValueError(f"missing columns: {miss}")
    raw, ep = episode_features(df)
    X = ep[FEATURES].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    XI = iso_feats(ep).replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    return raw.episode_id.to_numpy() - 1, X, XI


def load_labeled(folder):
    recs, X, XI, y_ep, traj_ep, rows = [], [], [], [], [], []
    for gi, p in enumerate(sorted(Path(folder).glob("*/*_labeled.csv"))):
        d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
        ei, x, xi = featurize(d)
        y = d.suspicious.astype(str).str.lower().eq("true").to_numpy()
        manual = d.v2_reference_origin.ne("assumed_false").to_numpy()
        frac = pd.Series(y).groupby(ei).mean().to_numpy()
        base = sum(len(a) for a in X)
        X.append(x); XI.append(xi); y_ep.append(frac >= 0.5); traj_ep.append(np.full(len(x), gi))
        rows.append(pd.DataFrame({"traj": gi, "ep": ei + base, "y": y, "manual": manual}))
    return (np.vstack(X), np.vstack(XI), np.concatenate(y_ep), np.concatenate(traj_ep),
            pd.concat(rows, ignore_index=True))


def _pre():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), RobustScaler())


def fit_models(X, XI, y, tr, max_neg=40000):
    rng = np.random.RandomState(SEED)
    P = _pre(); km = KMeans(8, n_init=5, random_state=SEED).fit(P.fit_transform(X[tr]))
    frac = np.bincount(km.labels_, minlength=8) / len(tr)
    imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=2).fit(imp.fit_transform(XI[tr]))
    pos, neg = tr[y[tr]], tr[~y[tr]]
    if len(neg) > max_neg:
        neg = rng.choice(neg, max_neg, replace=False)
    s = np.concatenate([pos, neg]); Ps = _pre(); xs = Ps.fit_transform(X[s])
    knn = KNeighborsClassifier(15, weights="distance", n_jobs=2).fit(xs, y[s])
    rf = RandomForestClassifier(200, max_depth=14, min_samples_leaf=10, class_weight="balanced_subsample",
                                n_jobs=2, random_state=SEED).fit(xs, y[s])
    return dict(P=P, km=km, frac=frac, imp=imp, iso=iso, Ps=Ps, knn=knn, rf=rf)


def score(m, X, XI):
    return {
        "rare_cluster": -m["frac"][m["km"].predict(m["P"].transform(X))],
        "isolation_forest": -m["iso"].score_samples(m["imp"].transform(XI)),
        "knn": m["knn"].predict_proba(m["Ps"].transform(X))[:, 1],
        "random_forest": m["rf"].predict_proba(m["Ps"].transform(X))[:, 1],
    }


def _f1(y, p):
    tp = (y & p).sum(); d = 2 * tp + (~y & p).sum() + (y & ~p).sum()
    return 2 * tp / d if d else 0.0


def fit(folder, out):
    X, XI, y, traj, rows = load_labeled(folder)
    X = np.where(np.isfinite(X), X, np.nan)
    n_t = traj.max() + 1
    pos = rows.groupby("traj").y.sum().sort_values(ascending=False)
    fold = {t: i % 3 for i, t in enumerate(pos.index)}
    oof = {k: np.full(len(X), np.nan) for k in ["rare_cluster", "isolation_forest", "knn", "random_forest"]}
    for j in range(3):
        va = np.isin(traj, [t for t in fold if fold[t] == j])
        sc = score(fit_models(X, XI, y, np.flatnonzero(~va)), X[va], XI[va])
        for k in oof: oof[k][va] = sc[k]
    lab = rows[rows.manual]
    th = {}
    for k in oof:
        cand = np.quantile(oof[k], IQ) if k == "isolation_forest" else (RGRID if k == "rare_cluster" else PGRID)
        yy = lab.y.to_numpy()
        th[k] = float(max(((_f1(yy, oof[k][lab.ep.to_numpy()] >= t), t) for t in cand))[1])
    models = fit_models(X, XI, y, np.arange(len(X)))
    joblib.dump({"models": models, "thresholds": th, "primary": PRIMARY, "features": FEATURES,
                 "n_trajectories": int(n_t)}, out)
    print("saved", out, "thresholds", th)


def predict(bundle_path, csv, out_dir):
    b = joblib.load(bundle_path); out = Path(out_dir)
    if out.exists():
        raise FileExistsError("choose a new output directory")
    old = Path(csv).name == "Data_track1.csv"
    df = pd.read_csv(csv, sep=";" if old else ",", decimal="," if old else ".", low_memory=False)
    ei, X, XI = featurize(df)
    sc = score(b["models"], X, XI)
    for k, s in sc.items():
        df[f"{k}_score"] = s[ei]; df[f"{k}_suspicious"] = (s >= b["thresholds"][k])[ei]
    df["suspicious"] = df[f"{b['primary']}_suspicious"]
    out.mkdir(parents=True)
    df.to_csv(out / "labeled.csv", index=False)
    df[~df.suspicious].to_csv(out / "retained.csv", index=False)
    print(f"{len(df):,} records, {int(df.suspicious.sum()):,} flagged by {b['primary']}")


if __name__ == "__main__":
    {"fit": lambda a: fit(*a), "predict": lambda a: predict(*a)}[sys.argv[1]](sys.argv[2:])
