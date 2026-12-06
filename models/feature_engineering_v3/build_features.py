"""Build record-level features for the 23 devices with Truth v3 labels.

Usage:
    python build_features.py <repo_snapshot_root> <output.pkl>

<repo_snapshot_root> must contain src/trajectory_cleanup and
data/Gound truth/GTruth_v3_manual/e_*/*_labeled.csv.

Feature groups (by what they need in production):
    a_  the record's own values, no other record needed
    b_  GROUP BY device and time window, no sorting
    c_  previous records only, needs sorting by time
    d_  new offline features: excursions, returns and local support
    e_  the team's existing 35 episode and cell-context features
No label column is used to build any feature.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = 6371000.0
WINDOWS = (1, 10, 60, 300, 3600)
CATEGORICAL = ["application_name", "message_name", "device_interface_type", "network",
               "geometry_type", "celltype_name", "indoor", "server", "apn_name"]


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    q = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(q, 0, 1)))


def own_values(d):
    out = pd.DataFrame(index=d.index)
    radius = pd.to_numeric(d.outer_radius, errors="coerce").clip(lower=0)
    out["a_log_radius"] = np.log1p(radius)
    out["a_has_inner_radius"] = (pd.to_numeric(d.inner_radius, errors="coerce") > 0).astype(float)
    out["a_sector_width"] = (pd.to_numeric(d.end_angle, errors="coerce")
                             - pd.to_numeric(d.start_angle, errors="coerce")) % 360
    out["a_flag_null"] = d.cell_updated_flag.isna().astype(float)
    out["a_flag_0"] = d.cell_updated_flag.eq(0).astype(float)
    out["a_flag_1"] = d.cell_updated_flag.eq(1).astype(float)
    return out


def window_features(d, epoch, radius):
    out = pd.DataFrame(index=d.index)
    for w in WINDOWS:
        bucket = np.floor(epoch / w).astype("int64")
        g = d.groupby(bucket, sort=False)
        rows = g.latitude.transform("size")
        dist = hav(d.latitude, d.longitude, g.latitude.transform("median"), g.longitude.transform("median"))
        out[f"b_log_dist_{w}s"] = np.log1p(dist)
        out[f"b_log_sep_{w}s"] = np.log1p((dist - radius).clip(lower=0))
        out[f"b_cells_{w}s"] = g.eci_nci.transform("nunique").astype(float)
        out[f"b_log_rows_{w}s"] = np.log1p(rows)
        out[f"b_cell_share_{w}s"] = d.groupby([bucket, d.eci_nci]).latitude.transform("size") / rows
    day = np.floor(epoch / 86400).astype("int64")
    day_rows = d.groupby(day).latitude.transform("size")
    cell_rows = d.groupby([day, d.eci_nci]).latitude.transform("size")
    out["b_cell_share_day"] = cell_rows / day_rows
    out["b_log_cell_rows_day"] = np.log1p(cell_rows)
    return out


def lookback_features(d, epoch, radius):
    out = pd.DataFrame(index=d.index)
    seps = []
    for k in (1, 2, 3):
        dist = hav(d.latitude, d.longitude, d.latitude.shift(k), d.longitude.shift(k))
        sep = (dist - radius - radius.shift(k)).clip(lower=0)
        out[f"c_log_dist_prev{k}"] = np.log1p(dist)
        out[f"c_log_sep_prev{k}"] = np.log1p(sep)
        seps.append(sep)
    gap = epoch - epoch.shift(1)
    out["c_log_gap_prev"] = np.log1p(gap.clip(lower=0))
    first = hav(d.latitude, d.longitude, d.latitude.shift(1), d.longitude.shift(1))
    out["c_log_speed_prev"] = np.log1p((first / gap.clip(lower=0.001) * 3.6).clip(upper=1e7))
    out["c_log_sep_speed_prev"] = np.log1p((seps[0] / gap.clip(lower=0.001) * 3.6).clip(upper=1e7))
    out["c_log_min_sep_prev3"] = np.log1p(pd.concat(seps, axis=1).min(axis=1))
    out["c_cell_changed"] = d.eci_nci.ne(d.eci_nci.shift()).astype(float)
    out["c_network_changed"] = d.network.ne(d.network.shift()).astype(float)
    return out, first, gap


def excursion_features(d, radius):
    """Episode features that look further than the neighbouring record.

    An excursion is a run of episodes that sit away from the local median route.
    It covers A-B-A, A-B-B-B-A and A-B1..Bn-A, not just one wrong record.
    """
    eid = (d.eci_nci.ne(d.eci_nci.shift()) | d.network.ne(d.network.shift())
           | d.latitude.ne(d.latitude.shift()) | d.longitude.ne(d.longitude.shift())).cumsum().to_numpy() - 1
    x = d.assign(_eid=eid, _r=radius)
    ep = x.groupby("_eid", sort=True).agg(size=("step", "size"), lat=("latitude", "first"),
                                          lon=("longitude", "first"), r=("_r", "max"),
                                          start=("_epoch", "first"), end=("_epoch", "last"),
                                          cell=("eci_nci", "first"), net=("network", "first"))
    out = pd.DataFrame(index=ep.index)
    lat, lon, r = ep.lat, ep.lon, ep.r.fillna(0)
    dp = hav(lat, lon, lat.shift(1), lon.shift(1))
    dn = hav(lat, lon, lat.shift(-1), lon.shift(-1))
    bridge = hav(lat.shift(1), lon.shift(1), lat.shift(-1), lon.shift(-1))
    out["d_log_detour"] = np.log1p((dp + dn) / (bridge + 1000))
    mx, my = np.radians(lon - lon.mean()) * np.cos(np.radians(lat.mean())) * R, np.radians(lat - lat.mean()) * R
    v1x, v1y, v2x, v2y = mx - mx.shift(1), my - my.shift(1), mx.shift(-1) - mx, my.shift(-1) - my
    norm = np.sqrt(v1x**2 + v1y**2) * np.sqrt(v2x**2 + v2y**2)
    out["d_turn_cos"] = ((v1x * v2x + v1y * v2y) / norm.where(norm > 0)).clip(-1, 1)

    mlat = lat.rolling(15, center=True, min_periods=3).median()
    mlon = lon.rolling(15, center=True, min_periods=3).median()
    mr = r.rolling(15, center=True, min_periods=3).median()
    anchor = hav(lat, lon, mlat, mlon)
    anchor_sep = (anchor - r - mr).clip(lower=0)
    out["d_log_anchor_dist"] = np.log1p(anchor)
    out["d_log_anchor_sep"] = np.log1p(anchor_sep)
    away = anchor_sep.gt(0).to_numpy()
    run = np.cumsum(np.r_[True, away[1:] != away[:-1]])
    n = len(ep)
    run_eps, run_rows, run_secs, run_back, run_bridge = (np.zeros(n), np.zeros(n), np.zeros(n),
                                                         np.zeros(n), np.full(n, np.nan))
    sizes, starts, ends, la, lo, ra = (ep["size"].to_numpy(), ep.start.to_numpy(), ep.end.to_numpy(),
                                       lat.to_numpy(), lon.to_numpy(), r.to_numpy())
    for rid in np.unique(run[away]):
        idx = np.flatnonzero(run == rid)
        a, b = idx[0], idx[-1]
        run_eps[idx], run_rows[idx], run_secs[idx] = len(idx), sizes[idx].sum(), max(ends[b] - starts[a], 0)
        if a > 0 and b < n - 1:
            sep = max(hav(la[a - 1], lo[a - 1], la[b + 1], lo[b + 1]) - ra[a - 1] - ra[b + 1], 0)
            run_bridge[idx], run_back[idx] = np.log1p(sep), float(sep == 0)
    out["d_away"] = away.astype(float)
    out["d_run_episodes"] = run_eps
    out["d_log_run_rows"] = np.log1p(run_rows)
    out["d_log_run_seconds"] = np.log1p(run_secs)
    out["d_run_returns"] = run_back
    out["d_log_run_bridge_sep"] = run_bridge

    overlap, available, nearest = np.zeros(n), np.zeros(n), np.full(n, np.inf)
    for k in [*range(1, 9), *range(-8, 0)]:
        o_lat, o_lon, o_r = lat.shift(k), lon.shift(k), r.shift(k)
        sep = (hav(lat, lon, o_lat, o_lon) - r - o_r).clip(lower=0).to_numpy()
        ok = ~np.isnan(sep)
        overlap[ok] += sep[ok] == 0
        available[ok] += 1
        nearest[ok] = np.minimum(nearest[ok], sep[ok])
    out["d_support_8"] = np.divide(overlap, available, out=np.full(n, np.nan), where=available > 0)
    out["d_log_nearest_sep_8"] = np.log1p(np.where(np.isfinite(nearest), nearest, np.nan))
    visits = ep.groupby("cell").cell.transform("size")
    out["d_log_cell_visits"] = np.log1p(visits)
    out["d_cell_visit_share"] = visits / n
    out["d_net_change_prev"] = ep.net.ne(ep.net.shift()).astype(float)
    out["d_net_change_next"] = ep.net.ne(ep.net.shift(-1)).astype(float)
    return out.reindex(eid).reset_index(drop=True).set_axis(d.index)


def team_features(d):
    from trajectory_cleanup.cell_features import FEATURES as CELL, make_context
    from trajectory_cleanup.episode_features import FEATURES as EPISODE, episode_features

    raw = d.drop(columns=["_epoch"])
    data, ep = episode_features(raw)
    _, cell = make_context(raw)
    table = ep[EPISODE].copy()
    for c in CELL:
        table[c + "_unknown"] = cell[c].isna().astype(float).to_numpy()
        table[c] = cell[c].fillna(0).to_numpy()
    index = data.episode_id.to_numpy() - ep.episode_id.iloc[0]
    out = table.iloc[index].reset_index(drop=True).set_axis(d.index)
    return out.add_prefix("e_")


def build_device(raw):
    d = raw.copy()
    ts = pd.to_datetime(d.timestamp, utc=True, format="ISO8601")
    d["_epoch"] = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    d = d.sort_values(["_epoch", "step"]).reset_index(drop=True)
    epoch = d["_epoch"]
    radius = pd.to_numeric(d.outer_radius, errors="coerce").clip(lower=0).fillna(0)
    a = own_values(d)
    b = window_features(d, epoch, radius)
    c, first, gap = lookback_features(d, epoch, radius)
    e = team_features(d)
    x = excursion_features(d, radius)
    meta = pd.DataFrame({"traj": d.traj, "step": d.step})
    source = d.label_source.astype(str)
    added = d.v3_added_suspicious.astype(str).str.lower().eq("true")
    meta["direct_manual"] = source.eq("manual_v2") | (added & ~source.eq("manual_v2_duplicate_any_suspicious"))
    meta["y"] = d.suspicious.astype(str).str.lower().eq("true")
    meta["base_reachu"] = ~(d.cell_updated_flag.isna() & d.apn_name.ne("ims"))
    meta["base_truth_v1"] = d.truth_v1_suspicious.astype(str).str.lower().eq("true")
    sec_med = d.groupby(np.floor(epoch).astype("int64"))
    sec_dist = hav(d.latitude, d.longitude, sec_med.latitude.transform("median"), sec_med.longitude.transform("median"))
    meta["base_old_rule_b"] = sec_dist > 17099.693
    speed = (first.fillna(0) / gap.fillna(0).clip(lower=0.001) * 3.6).clip(upper=1e7)
    meta["base_old_rule_c"] = (first.fillna(0) > 18298.434) & (speed > 1221034.312)
    cats = d[CATEGORICAL].astype("object").where(d[CATEGORICAL].notna(), "missing").add_prefix("cat_")
    return pd.concat([meta, cats, a, b, c, x, e], axis=1)


def main():
    root, output = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(root / "src"))
    frames = []
    for f in sorted((root / "data" / "Gound truth" / "GTruth_v3_manual").glob("e_*/*_labeled.csv")):
        frames.append(build_device(pd.read_csv(f, low_memory=False).assign(traj=f.parent.name)))
        print(f.parent.name, len(frames[-1]), flush=True)
    data = pd.concat(frames, ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_pickle(output)
    used = data[data.direct_manual]
    print("rows", len(data), "direct manual", len(used), "positive", int(used.y.sum()), "columns", data.shape[1])


if __name__ == "__main__":
    main()
