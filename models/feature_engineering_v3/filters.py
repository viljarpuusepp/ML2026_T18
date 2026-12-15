"""Compare simple filters by how well they clean the track, not only by label agreement.

Usage:
    python filters.py <checkout_of_main> <results_dir>

Reads data/labels/Labeled v5/*/*_labeled.csv and keeps the 449,045 records that are in
the v3 files. Writes filter_results.csv and filter_jumps_per_device.csv.

Three measures need no labels:
    records removed
    15-minute windows kept   windows that still have at least one record (Teet's criterion)
    impossible jumps left    steps between neighbouring kept records that need more than
                             1,000 km/h even after allowing for both circles
Precision, recall and F1 use the v3 direct hand labels.

The filters were chosen on these same 23 devices, so this is not an independent test.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cross_reference import HOLD, hav, truthy

WINDOW_S = 15 * 60
IMPOSSIBLE_KMH = 1000


def load(root):
    files = sorted((root / "data" / "labels" / "Labeled v5").glob("e_*/*_labeled.csv"))
    d = pd.concat([pd.read_csv(f, low_memory=False).assign(device=f.parent.name) for f in files],
                  ignore_index=True)
    d = d[truthy(d.v3_label_available)].copy()
    ts = pd.to_datetime(d.timestamp, utc=True, format="ISO8601")
    d["epoch_s"] = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    d["radius"] = pd.to_numeric(d.outer_radius, errors="coerce").clip(lower=0).fillna(0)
    source = d.label_source.astype(str)
    d["hand"] = source.eq("manual_v2") | (truthy(d.v3_added_suspicious)
                                          & ~source.eq("manual_v2_duplicate_any_suspicious"))
    d["y"] = truthy(d.v3_suspicious)
    d["window"] = d.device + "_" + np.floor(d.epoch_s / WINDOW_S).astype("int64").astype(str)
    return d.sort_values(["device", "epoch_s", "step"]).reset_index(drop=True)


class Track:
    """The records of all devices, sorted by device and time."""

    def __init__(self, d):
        self.device = d.device.factorize()[0]
        self.t = d.epoch_s.to_numpy()
        self.lat, self.lon, self.r = (d[c].to_numpy(float) for c in ("latitude", "longitude", "radius"))

    def __len__(self):
        return len(self.t)

    def gap(self, i, j, k=1.0):
        """Metres between the circles of records i and j, with the radii multiplied by k."""
        centre = hav(self.lat[i], self.lon[i], self.lat[j], self.lon[j])
        return np.maximum(0, centre - k * (self.r[i] + self.r[j]))

    def speed(self, gap_m, i, j):
        """km/h needed to cross the gap. A gap in zero seconds needs infinite speed."""
        dt = self.t[i] - self.t[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(dt > 0, gap_m / dt * 3.6, np.where(gap_m > 0, np.inf, 0))


def no_overlap(track):
    """Remove a record whose circle does not overlap the previous record's circle."""
    i = np.arange(1, len(track))
    remove = np.zeros(len(track), bool)
    remove[1:] = (track.gap(i, i - 1) > 0) & (track.device[i] == track.device[i - 1])
    return remove


def speed_bound(track, kmh=300, k=1.5):
    """Remove a record that needs more than `kmh` from the previous one, with wider circles."""
    i = np.arange(1, len(track))
    allowed = kmh / 3.6 * (track.t[i] - track.t[i - 1])
    remove = np.zeros(len(track), bool)
    remove[1:] = (track.gap(i, i - 1, k) > allowed) & (track.device[i] == track.device[i - 1])
    return remove


def away_and_back(track, limit_s=WINDOW_S):
    """If the device leaves an area and is back within `limit_s`, remove the records between.

    The record that returns to the area is kept. Needs records sorted by time.
    """
    remove = np.zeros(len(track), bool)
    returned = np.zeros(len(track), bool)
    for i in np.flatnonzero(no_overlap(track)):
        if remove[i] or returned[i]:
            continue
        a = i - 1                              # last kept record before the jump
        while a > 0 and remove[a]:
            a -= 1
        if track.device[a] != track.device[i]:
            continue
        j = i
        while j < len(track) and track.device[j] == track.device[a] and track.t[j] - track.t[a] <= limit_s:
            if track.gap(a, j) <= 0:           # back in the old area
                remove[i:j] = True
                returned[j] = True
                break
            j += 1
    return remove


def majority(track, bucket_s=60, share=0.5):
    """Remove a record that overlaps less than `share` of its device's records in the bucket.

    Needs no sorting. majority_filter.sql is the same filter as a query.
    """
    remove = np.zeros(len(track), bool)
    bucket = pd.Series(track.device).astype(str) + "_" + pd.Series(np.floor(track.t / bucket_s)).astype(str)
    for rows in bucket.groupby(bucket).indices.values():
        if len(rows) < 3:
            continue
        places, place_of, n = np.unique(np.column_stack([track.lat[rows], track.lon[rows], track.r[rows]]),
                                        axis=0, return_inverse=True, return_counts=True)
        if len(places) < 2:
            continue
        lat, lon, r = places.T
        overlap = hav(lat[:, None], lon[:, None], lat[None], lon[None]) <= r[:, None] + r[None]
        remove[rows] = ((overlap * n).sum(axis=1) / len(rows) < share)[place_of.ravel()]
    return remove


def majority_sql(d, query):
    """Run the query in SQLite on records in random order."""
    con = sqlite3.connect(":memory:")
    cols = ["device", "step", "epoch_s", "latitude", "longitude", "outer_radius"]
    d[cols].sample(frac=1, random_state=0).to_sql("records", con, index=False)
    out = pd.read_sql(query, con).set_index(["device", "step"])["remove"]
    return out.reindex(pd.MultiIndex.from_frame(d[["device", "step"]])).to_numpy()


def jumps_left(track, remove, only=None):
    kept = np.flatnonzero(~remove if only is None else ~remove & only)
    i, j = kept[1:], kept[:-1]
    same = track.device[i] == track.device[j]
    i, j = i[same], j[same]
    return int((track.speed(track.gap(i, j), i, j) > IMPOSSIBLE_KMH).sum())


def f1(remove, y):
    tp = (remove & y).sum()
    return 2 * tp / max(remove.sum() + y.sum(), 1)


def score(name, sorting, remove, d, track):
    hand, y = d.hand.to_numpy(), d.y.to_numpy()
    others = hand & d.device.ne(HOLD).to_numpy()
    tp = (remove & y & hand).sum()
    return {"filter": name, "needs_sorting": sorting, "removed": int(remove.sum()),
            "removed_pct": 100 * remove.mean(),
            "windows_kept_pct": 100 * d.window[~remove].nunique() / d.window.nunique(),
            "impossible_jumps_left": jumps_left(track, remove),
            "precision": tp / max((remove & hand).sum(), 1), "recall": tp / (y & hand).sum(),
            "f1": f1(remove[hand], y[hand]), "f1_excl_6621": f1(remove[others], y[others])}


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = load(root)
    track = Track(d)
    current = d.cell_updated_flag.isna() & d.apn_name.ne("ims")      # records Reach-U keeps
    filters = {
        "No filter": ("no", np.zeros(len(d), bool)),
        "Reach-U current filter": ("no", ~current.to_numpy()),
        "Truth v1 rules": ("yes", truthy(d.truth_v1_suspicious).to_numpy()),
        "No overlap with previous": ("yes", no_overlap(track)),
        "Speed bound 300 km/h, 1.5x radii": ("yes", speed_bound(track)),
        "Away and back, 15 min": ("yes", away_and_back(track)),
        "Majority in the same minute": ("no", majority(track)),
    }
    table = pd.DataFrame([score(n, s, f, d, track) for n, (s, f) in filters.items()])
    table.to_csv(out / "filter_results.csv", index=False)
    print(table.round(3).to_string(index=False))

    names = list(d.device.unique())
    pd.DataFrame([{"device": n, **{f: jumps_left(track, filters[f][1], track.device == k) for f in
                                   ("No filter", "Away and back, 15 min", "Majority in the same minute")}}
                  for k, n in enumerate(names)]).to_csv(out / "filter_jumps_per_device.csv", index=False)

    query = (Path(__file__).resolve().parent / "majority_filter.sql").read_text(encoding="utf-8")
    sql = majority_sql(d, query)
    different = int((sql != filters["Majority in the same minute"][1]).sum())
    print(f"\nmajority_filter.sql on unsorted records: {different} of {len(d)} decisions differ from Python")
    assert different == 0, "majority_filter.sql and majority() disagree"


if __name__ == "__main__":
    main()
