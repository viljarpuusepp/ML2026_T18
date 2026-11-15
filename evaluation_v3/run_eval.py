"""Trajectory-grouped nested evaluation on v3 labels.
Outer: 8 trajectory-grouped folds balanced by positive count (each trajectory tested once).
Inner: 3 grouped folds on the training trajectories choose each model's threshold (F1 on labeled rows).
"""
import json, time, sys
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from episode_features import FEATURES

SEED = 42
R = pd.read_pickle("data/records.pkl"); E = pd.read_pickle("data/episodes.pkl")
ISO = [c for c in E.columns if c.startswith("iso_")]
for c in FEATURES + ISO:
    E[c] = E[c].replace([np.inf, -np.inf], np.nan)
# row -> episode index
E["eidx"] = np.arange(len(E))
key = E.set_index(["traj", "episode_id"]).eidx
R["eidx"] = key.reindex(pd.MultiIndex.from_arrays([R.traj, R.episode_id])).values
assert R.eidx.notna().all()
R["eidx"] = R.eidx.astype(int)
g = R.groupby("eidx")
E["pos_frac"] = g.y.mean().reindex(E.eidx).values
E["lab_rows"] = g.manual.sum().reindex(E.eidx).values
E["y"] = E.pos_frac >= 0.5
E["labeled"] = E.lab_rows > 0
X = E[FEATURES].to_numpy(np.float32); XI = E[ISO].to_numpy(np.float32)
etraj = E.traj.to_numpy(); n_traj = etraj.max() + 1

# balanced outer folds
pos = R.groupby("traj").y.sum().sort_values(ascending=False)
K = 8; load = np.zeros(K); size = np.zeros(K); fold_of = {}
for t, p in pos.items():
    f = int(np.argmin(load + 1e-6 * size)); fold_of[t] = f; load[f] += p; size[f] += (R.traj == t).sum()
print("outer fold positives", load.astype(int), flush=True)

def f1(y, p):
    tp = (y & p).sum(); d = 2 * tp + (~y & p).sum() + (y & ~p).sum()
    return 2 * tp / d if d else 0.0

def pre():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), RobustScaler())

def subsample(tr, rng, max_neg=40000):
    p = tr[E.y.to_numpy()[tr]]; n = tr[~E.y.to_numpy()[tr]]
    if len(n) > max_neg: n = rng.choice(n, max_neg, replace=False)
    return np.concatenate([p, n])

def score_models(tr, te):
    """Fit on episodes tr, return dict of episode-level scores for te (higher = more suspicious)."""
    rng = np.random.RandomState(SEED); out = {}
    P = pre(); xt = P.fit_transform(X[tr])
    km = KMeans(8, n_init=5, random_state=SEED).fit(xt)
    frac = np.bincount(km.labels_, minlength=8) / len(tr)
    out["rare_cluster"] = -frac[km.predict(P.transform(X[te]))]
    imp = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=2).fit(imp.fit_transform(XI[tr]))
    out["isolation_forest"] = -iso.score_samples(imp.transform(XI[te]))
    out["_iso_train"] = -iso.score_samples(imp.transform(XI[tr]))
    out["_rare_frac_train"] = frac
    ytr = E.y.to_numpy()
    if ytr[tr].sum() >= 5:
        s = subsample(tr, rng); Ps = pre(); xs = Ps.fit_transform(X[s])
        knn = KNeighborsClassifier(15, weights="distance", n_jobs=2).fit(xs, ytr[s])
        out["knn"] = knn.predict_proba(Ps.transform(X[te]))[:, list(knn.classes_).index(True)]
        rf = RandomForestClassifier(200, max_depth=14, min_samples_leaf=10, class_weight="balanced_subsample",
                                    n_jobs=2, random_state=SEED).fit(xs, ytr[s])
        out["random_forest"] = rf.predict_proba(Ps.transform(X[te]))[:, list(rf.classes_).index(True)]
    else:
        out["knn"] = np.zeros(len(te)); out["random_forest"] = np.zeros(len(te))
    return out

GRID = {
    "rare_cluster": -np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.15]),
    "knn": np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
    "random_forest": np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
}
IQ = [0.80, 0.90, 0.95, 0.98, 0.99, 0.995]

def pick(method, sc, tr, extra):
    # best threshold by F1 over labeled rows of the inner-validation episodes
    ys = R_eval_y(tr)
    cand = np.quantile(extra["iso_train"], IQ) if method == "isolation_forest" else GRID[method]
    best = max(((f1(ys[0], ys[1](sc, t)), t) for t in cand), key=lambda z: (z[0], z[1]))
    return best[1]

# row-level helper for inner scoring: expand episode scores to labeled rows
rows_by_ep = None
Ry = R.y.to_numpy(); Rm = R.manual.to_numpy(); Re = R.eidx.to_numpy(); Rt = R.traj.to_numpy()
order = np.argsort(Re, kind="stable"); Re_s = Re[order]
def R_eval_y(eps):
    mask = np.isin(Re, eps) & Rm
    yy = Ry[mask]; ee = Re[mask]
    pos = np.searchsorted(eps_sorted_cache["e"], ee) if False else None
    return yy, (lambda sc, t, ee=ee, eps=eps: sc_map(sc, eps, ee) >= t)
def sc_map(sc, eps, ee):
    srt = np.argsort(eps); return sc[srt][np.searchsorted(eps[srt], ee)]
eps_sorted_cache = {}

T0 = time.time()
n = len(R); methods = ["rare_cluster", "isolation_forest", "knn", "random_forest"]
flag_tuned = {m: np.zeros(n, bool) for m in methods}; flag_default = {m: np.zeros(n, bool) for m in methods[:2]}
score_row = {m: np.full(n, np.nan, np.float32) for m in methods}
chosen = []
for f in range(K):
    te_t = [t for t, ff in fold_of.items() if ff == f]; tr_t = [t for t in fold_of if fold_of[t] != f]
    te = np.flatnonzero(np.isin(etraj, te_t)); tr = np.flatnonzero(np.isin(etraj, tr_t))
    # inner OOF scores on training episodes (3 grouped folds)
    inner = {m: np.full(len(tr), np.nan) for m in methods}
    tt = np.array(sorted(tr_t)); ing = {t: i % 3 for i, t in enumerate(sorted(tr_t, key=lambda t: -pos[t]))}
    for j in range(3):
        v_t = [t for t in tr_t if ing[t] == j]
        vm = np.isin(etraj[tr], v_t)
        sc = score_models(tr[~vm], tr[vm])
        for m in methods: inner[m][vm] = sc[m]
    th = {}
    for m in methods:
        yy, mk = R_eval_y(tr)
        cand = np.quantile(inner[m], IQ) if m == "isolation_forest" else GRID[m]
        th[m] = max(((f1(yy, mk(inner[m], t)), t) for t in cand), key=lambda z: (z[0], z[1]))[1]
    sc = score_models(tr, te)
    rr = np.isin(Re, te) ; ee = Re[rr]
    for m in methods:
        s_row = sc_map(sc[m], te, ee)
        score_row[m][rr] = s_row
        flag_tuned[m][rr] = s_row >= th[m]
    # defaults (Viljar's settings): rare <=5% of training episodes; IF 95th pct of training scores
    flag_default["rare_cluster"][rr] = sc_map(sc["rare_cluster"], te, ee) >= -0.05
    flag_default["isolation_forest"][rr] = sc_map(sc["isolation_forest"], te, ee) >= np.quantile(sc["_iso_train"], 0.95)
    chosen.append({"fold": f, "test_trajs": te_t, "thresholds": {m: float(th[m]) for m in methods}})
    print(f"fold {f+1}/{K} done {time.time()-T0:.0f}s thresholds {chosen[-1]['thresholds']}", flush=True)

out = R[["traj", "tid", "step", "eidx", "y", "manual", "origin", "v1", "reachu"]].copy()
out["fold"] = out.traj.map(fold_of)
for m in methods:
    out[f"{m}_tuned"] = flag_tuned[m]; out[f"{m}_score"] = score_row[m]
for m in flag_default: out[f"{m}_default"] = flag_default[m]
out.to_pickle("data/oof.pkl")
json.dump({"folds": chosen, "fold_of": {R.drop_duplicates('traj').set_index('traj').tid[t]: f for t, f in fold_of.items()}}, open("data/oof_meta.json", "w"), indent=1)
print("done", time.time() - T0)
