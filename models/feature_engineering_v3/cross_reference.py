"""Score the circle-overlap rules against three label references.

Usage:
    python cross_reference.py <checkout_of_main> <results_dir>

Reads data/Gound truth/Labeled v5/*/*_labeled.csv (23 devices, 535,572 records).

References:
    v3 hand   Truth v3 direct hand labels only (no Truth v1 fill-in, no inferred duplicates)
    v4 pattern  Marielin's v4 pattern labels (label=1 means suspicious)
    v5        union of v3 and v4 pattern

Neighbours ("previous" and "next" record) are found in two populations:
    v3 rows   only records that are in the v3 files (as in evaluate.py)
    all rows  every record in the v5 files, before any filter

Nothing here is trained, so there are no folds. The rules were chosen on the v3 hand labels
in evaluate.py, so the v3 rows are not an independent test of them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

R = 6371008.8
HOLD = "e_6621_SC_1_128"


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    q = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(q, 0, 1)))


def truthy(s):
    return s.astype(str).str.lower().eq("true")


def separations(d):
    """Gap in metres between this record's circle and the previous / next record's circle."""
    lat, lon = d.latitude, d.longitude
    r = pd.to_numeric(d.outer_radius, errors="coerce").clip(lower=0).fillna(0)
    prev = (hav(lat, lon, lat.shift(1), lon.shift(1)) - r - r.shift(1)).clip(lower=0)
    nxt = (hav(lat, lon, lat.shift(-1), lon.shift(-1)) - r - r.shift(-1)).clip(lower=0)
    return prev.fillna(0).to_numpy(), nxt.fillna(0).to_numpy()


def load(root):
    frames = []
    for f in sorted((root / "data" / "Gound truth" / "Labeled v5").glob("e_*/*_labeled.csv")):
        d = pd.read_csv(f, low_memory=False).assign(traj=f.parent.name)
        ts = pd.to_datetime(d.timestamp, utc=True, format="ISO8601")
        d["_epoch"] = (ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
        d = d.sort_values(["_epoch", "step"]).reset_index(drop=True)
        d["sep_prev_all"], d["sep_next_all"] = separations(d)
        in_v3 = truthy(d.v3_label_available)
        d["sep_prev_v3"], d["sep_next_v3"] = np.nan, np.nan
        sub = d[in_v3]
        p, n = separations(sub)
        d.loc[in_v3, "sep_prev_v3"], d.loc[in_v3, "sep_next_v3"] = p, n
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    source = d.label_source.astype(str)
    d["in_v3"] = truthy(d.v3_label_available)
    d["v3_hand"] = d.in_v3 & (source.eq("manual_v2")
                              | (truthy(d.v3_added_suspicious) & ~source.eq("manual_v2_duplicate_any_suspicious")))
    d["y_v3"] = truthy(d.v3_suspicious)
    d["in_v4"] = truthy(d.v4_pattern_label_available)
    d["y_v4"] = truthy(d.v4_pattern_suspicious)
    d["y_v5"] = truthy(d.suspicious)
    return d


def score(y, flag, value, other):
    tp, fp, fn = int(np.sum(flag & y)), int(np.sum(flag & ~y)), int(np.sum(~flag & y))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    yo, fo = y[other], flag[other]
    tpo = np.sum(fo & yo)
    f1o = 2 * tpo / max(fo.sum() + yo.sum(), 1)
    return {"records": len(y), "suspicious": int(y.sum()), "TP": tp, "FP": fp, "FN": fn,
            "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "f1_excl_6621": f1o, "flagged_share": float(flag.mean()),
            "roc_auc": roc_auc_score(y, value) if 0 < y.sum() < len(y) else np.nan,
            "average_precision": average_precision_score(y, value) if y.any() else np.nan}


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = load(root)
    refs = {"v3 hand": (d.v3_hand, "y_v3"), "v4 pattern": (d.in_v4, "y_v4"), "v5": (d.in_v4 | d.in_v3, "y_v5")}
    rows = []
    for pop in ("v3", "all"):
        prev, nxt = d[f"sep_prev_{pop}"].to_numpy(), d[f"sep_next_{pop}"].to_numpy()
        rules = {
            "no overlap with previous": (prev > 0, prev),
            "no overlap with previous and next": ((prev > 0) & (nxt > 0), np.minimum(prev, nxt)),
            "no overlap with previous or next": ((prev > 0) | (nxt > 0), np.maximum(prev, nxt)),
        }
        for ref, (mask, col) in refs.items():
            m = mask.to_numpy() & (d.in_v3.to_numpy() if pop == "v3" else True)
            y = d[col].to_numpy()[m]
            other = d.traj.ne(HOLD).to_numpy()[m]
            for name, (flag, value) in rules.items():
                rows.append({"neighbours_from": f"{pop} rows", "reference": ref, "rule": name,
                             **score(y, flag[m], value[m], other)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "cross_reference_metrics.csv", index=False)

    # Which v4 pattern flags agree with the hand labels? Split v4 by circle overlap.
    prev, nxt = d.sep_prev_all.to_numpy(), d.sep_next_all.to_numpy()
    jump = (prev > 0) | (nxt > 0)
    hand = d.v3_hand.to_numpy() & d.in_v4.to_numpy()
    y3, y4 = d.y_v3.to_numpy(), d.y_v4.to_numpy()
    groups = {
        "v4 suspicious, circles separate from a neighbour": y4 & jump,
        "v4 suspicious, circles overlap both neighbours": y4 & ~jump,
        "v4 not suspicious": ~y4,
    }
    split = []
    for name, g in groups.items():
        both = g & d.in_v4.to_numpy()
        split.append({"group": name, "records": int(both.sum()),
                      "hand_labelled": int((g & hand).sum()),
                      "hand_suspicious": int((g & hand & y3).sum()),
                      "hand_suspicious_share": (g & hand & y3).sum() / max((g & hand).sum(), 1)})
    pd.DataFrame(split).to_csv(out / "v4_split_by_overlap.csv", index=False)

    # Candidate stricter pattern label: v4 pattern AND circles separate from a neighbour.
    cand = []
    yh = y3[hand]
    for name, flag in {"v4 pattern": y4, "v4 pattern and no overlap with previous or next": y4 & jump,
                       "no overlap with previous or next": jump}.items():
        f = flag[hand]
        tp, fp, fn = int(np.sum(f & yh)), int(np.sum(f & ~yh)), int(np.sum(~f & yh))
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        cand.append({"label": name, "flagged_all_records": int((flag & d.in_v4.to_numpy()).sum()),
                     "flagged_share_all": float((flag & d.in_v4.to_numpy()).sum() / d.in_v4.sum()),
                     "hand_TP": tp, "hand_FP": fp, "hand_FN": fn, "hand_precision": p, "hand_recall": r,
                     "hand_f1": 2 * p * r / (p + r) if p + r else 0.0})
    pd.DataFrame(cand).to_csv(out / "stricter_pattern_label.csv", index=False)

    pd.set_option("display.width", 220)
    print(metrics.round(3).to_string(index=False))
    print(pd.DataFrame(split).round(3).to_string(index=False))
    print(pd.DataFrame(cand).round(3).to_string(index=False))
    print("records", len(d), "v3 rows", int(d.in_v3.sum()), "v3 hand", int(d.v3_hand.sum()),
          "v4 rows", int(d.in_v4.sum()))


if __name__ == "__main__":
    main()
