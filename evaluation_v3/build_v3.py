"""Build record- and episode-level feature tables from the v3 labeled files."""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from episode_features import FEATURES, episode_features, distance

LAB = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True, parents=True)
ISO = ["prev_log_center_distance_m","prev_log_gap_s","prev_nonpositive_gap","next_log_center_distance_m",
       "next_log_gap_s","next_nonpositive_gap","log_episode_rows","log_episode_duration_s"]

def iso_feats(e):
    o = pd.DataFrame(index=e.index)
    for side, off in (("prev",1),("next",-1)):
        other = e.shift(off)
        d = distance(e.lat,e.lon,other.lat,other.lon)
        g = (e.start-other.end if side=="prev" else other.start-e.end).dt.total_seconds()
        o[f"{side}_log_center_distance_m"]=np.log1p(d)
        o[f"{side}_log_gap_s"]=np.log1p(g.clip(lower=0))
        o[f"{side}_nonpositive_gap"]=(g<=0).astype(int)
    o["log_episode_rows"]=np.log1p(e["size"])
    o["log_episode_duration_s"]=np.log1p((e.end-e.start).dt.total_seconds().clip(lower=0))
    return o[ISO]

rows, eps = [], []
for gi, p in enumerate(sorted(LAB.glob("*/*_labeled.csv"))):
    d = pd.read_csv(p, low_memory=False, encoding="utf-8-sig")
    tid = p.parent.name
    raw, ep = episode_features(d)
    ep = ep.rename(columns={"size":"ep_size"})
    X = ep[FEATURES].copy()
    X = pd.concat([X, iso_feats(ep.rename(columns={"ep_size":"size"})).add_prefix("iso_")], axis=1)
    X["traj"] = gi; X["episode_id"] = ep.episode_id.values
    X["ep_start_step"]=ep.start_step.values
    eps.append(X)
    r = pd.DataFrame({
        "traj": gi, "tid": tid, "step": d.step.values, "episode_id": raw.episode_id.values,
        "y": d.suspicious.astype(str).str.lower().eq("true").values,
        "origin": d.v2_reference_origin.values,
        "v1": d.truth_v1_suspicious.astype(str).str.lower().eq("true").values,
        "reachu": (~(d.cell_updated_flag.isna() & d.apn_name.ne("ims"))).values,
        "network": d.network.values})
    rows.append(r)
    print(gi, tid, len(d), len(ep), flush=True)
R = pd.concat(rows, ignore_index=True); E = pd.concat(eps, ignore_index=True)
R["manual"] = R.origin.ne("assumed_false")
R.to_pickle(OUT/"records.pkl"); E.to_pickle(OUT/"episodes.pkl")
print(len(R), len(E), R.y.sum(), R.manual.sum())
