# RULE-BASED LABELING: no model is trained and no threshold is learned.
# This program reads data_mod.csv and OVERWRITES existing generated CSV/JSON
# files in trajectory_results_network_accuracy when run. Preserve the agreed
# ground-truth v1 file before rerunning. pandas and NumPy are required.
# Imports provide tabular operations, numerical math, combinations and JSON.
# math is imported but not used.
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from core.config import configured_path, load_config
from core.validation import require_writable_run, validate_paths
from trajectory_cleanup.output_paths import available_output_path


def hav(a, b, c, e):
    """Haversine distance takes two latitude/longitude pairs in decimal degrees.

    Convert to radians; clip rounding error; use Earth radius 6,371,000 m.
    The returned center-to-center distance is in meters.
    """
    a, b, c, e = map(np.radians, [a, b, c, e])
    q = (
        np.sin((c - a) / 2) ** 2
        + np.cos(a) * np.cos(c) * np.sin((e - b) / 2) ** 2
    )
    return 12742000 * np.arcsin(np.sqrt(np.clip(q, 0, 1)))

def sep(a, b):
    """Lower-bound separation of two circular uncertainty areas: center distance minus both episode radii, floored at zero. Circles approximate all sectors."""
    return max(
        0.0, float(hav(a.lat, a.lon, b.lat, b.lon)) - a.radius - b.radius,
    )

def mask(data, rule):
    """Returns which rows match every condition in an exclusion rule.C ombinations of top single filters, selected by train precision with minimum support."""
    # Start with all rows eligible.
    m = pd.Series(True, index=data.index)
    # Intersect with each equality condition; missing is matched as <missing>.
    for c, v in rule:
        m &= data[c].fillna("<missing>").astype(str).eq(v)
    # Return a Boolean mask where True means the rule removes the row.
    return m

def stats(data, rule):
    """Measure agreement of an exclusion rule against heuristic suspicious labels.

    Count matches, suspicious removed (TP), and not-suspicious removed (FP);
    precision = TP / matched, recall = TP / all suspicious. Undefined ratios
    are missing. These are agreement metrics, not real-world accuracy.
    """
    m = mask(data, rule)
    y = data.suspicious
    tp = int((m & y).sum())
    fp = int((m & ~y).sum())
    return {
        "matched": int(m.sum()),
        "suspicious_removed": tp,
        "not_suspicious_removed": fp,
        "precision": tp / int(m.sum()) if m.sum() else np.nan,
        "suspicious_recall": tp / int(y.sum()) if y.sum() else np.nan,
    }

def dist(x, y):
    """Calculates the distance between two points. Helper for center distance; unavailable neighbors yield missing values."""
    return float(hav(x.lat, x.lon, y.lat, y.lon)) if x and y else np.nan

def add_time_features(df, ts):
    """# Parse event timestamps; invalid strings become missing. Calculate signed gaps
    # to previous and next rows in input order, flag negative gaps and gaps > 1 h,
    # and flag deviations from the observed rat_id/network pairings. The source
    # timestamps are not independent arrival times and may be wrong.
    """
    
    df["time_invalid"] = ts.isna()
    df["time_gap_prev_s"] = ts.diff().dt.total_seconds()
    df["time_gap_next_s"] = -ts.diff(-1).dt.total_seconds()
    df["time_order_issue"] = (
        (df.time_gap_prev_s < 0) | (df.time_gap_next_s < 0) | df.time_invalid
    )
    df["time_long_gap"] = (df.time_gap_prev_s > 3600) | (df.time_gap_next_s > 3600)


def add_missing_val_indicators(df):
    """For each listed field, add a Boolean missing-value indicator."""
    for c in [
        "cell_updated_flag",
        "apn_name",
        "device_interface_type",
        "server",
        "application_name",
        "message_name",
    ]:
        df[c + "_missing"] = df[c].isna()

def add_radii_features(df, radius_multiplier_4g=1.0):
    if not np.isfinite(radius_multiplier_4g) or radius_multiplier_4g <= 0:
        raise ValueError("4G radius multiplier must be finite and positive")
    # Use the supplied radii by default. A factor of two reproduces the
    # historical first-dataset reference; it is not a calibrated uncertainty.
    df["uncertainty_radius_multiplier"] = np.where(
        df.network.eq("4G"), radius_multiplier_4g, 1.0
    )
    # Keep the supplied radius and derive the effective radius in meters.
    df["effective_outer_radius_m"] = (df.outer_radius * df.uncertainty_radius_multiplier)

def assign_episode_id(df):
    # Split runs at network changes so their uncertainty treatment stays explicit.
    # Start a new episode when cell ID, latitude, longitude, or network changes.
    # This uses file order and does not merge different but overlapping cells.
    return (
        df.eci_nci.ne(df.eci_nci.shift())
        | df.latitude.ne(df.latitude.shift())
        | df.longitude.ne(df.longitude.shift())
        | df.network.ne(df.network.shift())
    ).cumsum()

def create_episode_summaries(df):
    # Summarize each episode: first/last step, count, center, largest effective
    # radius, first/last time and cell. Parse times and compute duration.
    # E is an ordered list of episode records; N is the number of episodes.
    e = (
        df.groupby("episode_id", sort=True)
        .agg(
            start_step=("step", "first"),
            end_step=("step", "last"),
            size=("step", "size"),
            lat=("latitude", "first"),
            lon=("longitude", "first"),
            radius=("effective_outer_radius_m", "max"),
            start=("timestamp", "first"),
            end=("timestamp", "last"),
            cell=("eci_nci", "first"),
        )
        .reset_index()
    )
    e["start"] = pd.to_datetime(e.start, errors="coerce")
    e["end"] = pd.to_datetime(e.end, errors="coerce")
    e["duration_s"] = (e.end - e.start).dt.total_seconds()

    return list(e.itertuples(index=False))

def get_episode_features(E, N):
    # Collect one dictionary of calculated features per episode.
    features = []

    # For each episode, compare its location and time with surrounding episodes.
    for i, a in enumerate(E):
        # At the file boundaries, an absent neighbor is represented by None.
        prev = E[i - 1] if i else None
        nex = E[i + 1] if i + 1 < N else None

        # Calculate center distances and lower-bound separations to both neighbors.
        dp = dist(a, prev)
        dn = dist(a, nex)
        sp = sep(a, prev) if prev else np.nan
        sn = sep(a, nex) if nex else np.nan

        # Inspect up to four episodes before and after. Count how many circular
        # areas on each side overlap the current episode.
        before = E[max(0, i - 4): i]
        after = E[i + 1: i + 5]
        bs = sum(sep(a, b) == 0 for b in before)
        ass = sum(sep(a, b) == 0 for b in after)

        # A bridge exists if any preceding and following areas overlap. nearbridge
        # is the stricter version comparing only the immediate neighbors.
        bridge = any(sep(b, c) == 0 for b in before for c in after)
        nearbridge = (sep(prev, nex) == 0) if prev and nex else False

        # Evidence for an excursion: surrounded by a geographically coherent area,
        # distinct from it on both sides.
        # An isolated excursion is >500 m from both adjacent areas while those
        # adjacent areas overlap. 500 m is a fixed exploratory threshold.
        isolated = bool(prev and nex and sp > 500 and sn > 500 and nearbridge)

        # A wider-window excursion occurs if a before/after pair overlaps each
        # other and the current area is >500 m from both members of the pair.
        multi = any(
            sep(b, c) == 0 and sep(a, b) > 500 and sep(a, c) > 500
            for b in before
            for c in after
        )

        # Large inconsistent jump without spatial return is uncertain, including at
        # file boundaries.
        # Mark either neighbor as a large separation if its lower-bound distance
        # exceeds 10 km; this is a fixed exploratory threshold.
        bigprev = bool(prev and sp > 10000)
        bignext = bool(nex and sn > 10000)

        # Gap from the previous episode end to the current episode start, seconds.
        dtp = (
            (a.start - prev.end).total_seconds()
            if prev and pd.notna(a.start) and pd.notna(prev.end)
            else np.nan
        )

        # Gap from the current episode end to the next episode start, seconds.
        dtn = (
            (nex.start - a.end).total_seconds()
            if nex and pd.notna(a.end) and pd.notna(nex.start)
            else np.nan
        )

        # Minimum implied speed = minimum separation / positive gap * 3.6 km/h.
        # Missing or nonpositive gaps have no calculated speed. Radius uncertainty
        # means actual travel speed can be higher than this lower bound.
        vp = sp / dtp * 3.6 if dtp > 0 else np.nan
        vn = sn / dtn * 3.6 if dtn > 0 else np.nan

        # Undefined timing is uncertain, not evidence that a jump is physically
        # impossible.
        # A >10 km separation is timing-uncertain when speed is missing or >250
        # km/h.
        # A bad timestamp or ordering can cause the same signal as a bad location.
        badprev = bigprev and (not np.isfinite(vp) or vp > 250)
        badnext = bignext and (not np.isfinite(vn) or vn > 250)

        # Either return-pattern detector is sufficient to call this an excursion.
        excursion = isolated or multi

        # An excursion is time-plausible only if both adjacent speeds are available
        # and <=250 km/h. The threshold is fixed, not a measured speed limit.
        plausible_return = (
            excursion
            and np.isfinite(vp)
            and np.isfinite(vn)
            and vp <= 250
            and vn <= 250
        )

        # Flag an excursion without plausible timing, or either timing-uncertain
        # large separation. A problematic boundary can flag both adjacent episodes.
        suspicious = (excursion and not plausible_return) or badprev or badnext

        # Assign one reason by priority: uncertain return, uncertain large jump,
        # plausible return, plausible long jump, then no strong spatial conflict.
        reason = (
            "return_excursion_timing_uncertain"
            if excursion and not plausible_return
            else "large_jump_timing_uncertain"
            if badprev or badnext
            else "return_time_plausible"
            if plausible_return
            else "long_jump_time_plausible"
            if bigprev or bignext
            else "no_strong_spatial_conflict"
        )

        # All episodes get low confidence; it is not a probability or calibration.
        conf = "low"

        # Save episode size, distances, overlap, gaps, speeds, support counts,
        # return and jump features, provisional label, confidence, and reason.
        # Each episode feature will later be copied onto all of its rows.
        features.append(
            dict(
                episode_id=a.episode_id,
                episode_size=a.size,
                episode_duration_s=a.duration_s,
                prev_center_distance_m=dp,
                next_center_distance_m=dn,
                prev_min_separation_m=sp,
                next_min_separation_m=sn,
                prev_area_overlap=(sp == 0) if prev else None,
                next_area_overlap=(sn == 0) if nex else None,
                prev_episode_gap_s=dtp,
                next_episode_gap_s=dtn,
                prev_min_speed_kmh=vp,
                next_min_speed_kmh=vn,
                support_before_4=bs,
                support_after_4=ass,
                return_bridge_4=bridge,
                isolated_return=isolated,
                repeated_excursion=bool(excursion and a.size > 1),
                large_spatial_discontinuity=bigprev or bignext,
                suspicious=suspicious,
                confidence=conf,
                reason=reason,
            ),
        )

    return features

def build_v1(input_path: Path, output_dir: Path, *, radius_multiplier_4g=1.0, pbar=None) -> None:

    d = pd.read_csv(input_path)
    assert d.step.is_unique and d.step.notna().all()
    n = len(d)

    t = pd.to_datetime(d.timestamp, errors="coerce")
    add_time_features(d, t)

    # flag deviations from the observed rat_id/network pairings.
    d["rat_network_mismatch"] = ~(
        ((d.rat_id == 23) & (d.network == "5G"))
        | ((d.rat_id == 6) & (d.network == "4G"))
    )

    add_missing_val_indicators(d)
    add_radii_features(d, radius_multiplier_4g)

    d["episode_id"] = assign_episode_id(d)

    E = create_episode_summaries(d)
    N = len(E)

    features = get_episode_features(E, N)
    f = pd.DataFrame(features) # Create an episode feature table to support a second pattern pass.

    # A -> B -> A -> B: preserve the new location if the first B is reachable
    # from the earlier A, the B observations are near in time, and the last B
    # has repeated observations. The intervening A remains a suspicious return.
    # Initialize the flag used for a supported A-B-A-B transition.
    f["supported_transition"] = False

    # Slide a four-episode window over the full sequence, using later data.
    for i in range(3, N):

        # Assign the four episodes in the window to A, B, old A, and new B.
        a, b, old, new = E[i - 3: i + 1]

        # Calculate the time available for the first A-to-B transition.
        gap = (
            (b.start - a.end).total_seconds()
            if pd.notna(b.start) and pd.notna(a.end)
            else np.nan
        )

        # Measure elapsed time between the two B episode starts.
        span = (
            (new.start - b.start).total_seconds()
            if pd.notna(new.start) and pd.notna(b.start)
            else np.nan
        )

        # Calculate first A-to-B minimum implied speed for a positive gap.
        speed = sep(a, b) / gap * 3.6 if gap > 0 else np.nan

        # Require final B to have >=2 rows; each A pair and B pair must overlap;
        # A and B must be separated by >500 m; first transition must be <=250 km/h;
        # and B starts must be no more than 60 seconds apart. The conditions are
        # heuristics: repeated network events are not independent confirmation.
        if (
            new.size >= 2
            and sep(a, old) == 0
            and sep(b, new) == 0
            and sep(a, b) > 500
            and np.isfinite(speed)
            and speed <= 250
            and 0 <= span <= 60
        ):
            # For the first and final B episodes, override earlier labels and
            # reasons.
            for j in (i - 2, i):
                # Mark each matching B episode as belonging to a supported
                # transition.
                f.loc[j, "supported_transition"] = True
                # Retain the B episode, even if its first-pass label was
                # suspicious.
                f.loc[j, "suspicious"] = False
                # Record that the supported transition overrode the first-pass
                # reason.
                f.loc[j, "reason"] = "supported_transition_aba_b"
                # Retain the same qualitative low confidence. The intervening A is
                # not
                # changed by this override and keeps its first-pass classification.
                f.loc[j, "confidence"] = "low"

    # Join episode features back to every input row, enforcing many-to-one
    # episode correspondence and preserving input order.
    f = pd.DataFrame(f)
    d = d.merge(f, on="episode_id", validate="many_to_one", sort=False)

    # Mark high implied speed without an isolated return or four-episode bridge;
    # this is a timing/spatial disagreement proxy, not a diagnosis.
    d["time_spatial_disagreement"] = (
        ((d.prev_min_speed_kmh > 250) | (d.next_min_speed_kmh > 250))
        & (~d.isolated_return)
        & (~d.return_bridge_4)
    )

    # Flag nonpositive neighboring episode gaps. Missing boundary gaps are not
    # flagged by this comparison.
    d["time_speed_undefined"] = (d.prev_episode_gap_s <= 0) | (
        d.next_episode_gap_s <= 0
    )

    # Combine row time-order issues, disagreement, and undefined-speed signals.
    # The proxy does not detect every inaccurate or delayed timestamp.
    d["time_unreliable_proxy"] = (
        d.time_order_issue | d.time_spatial_disagreement | d.time_speed_undefined
    )

    # Check that the row count, unique identifiers, and nonmissing labels survive.
    assert len(d) == n and d.step.is_unique and d.suspicious.notna().all()

    # Keep rows labeled not suspicious; these are not independently verified.
    kept = d.loc[~d.suspicious].copy()

    # For mapping, calculate the previous RETAINED record in retained row order.
    for col in ["step", "latitude", "longitude", "timestamp"]:
        # Shift step, coordinates and timestamp; the first retained row is blank.
        kept["prev_retained_" + col] = kept[col].shift()

    # Add those four fields to all labeled rows by step. Suspicious rows receive
    # blanks, while the original prev_latitude/longitude remain unchanged.
    d = d.merge(
        kept[
            [
                "step",
                "prev_retained_step",
                "prev_retained_latitude",
                "prev_retained_longitude",
                "prev_retained_timestamp",
            ]
        ],
        on="step",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    # Write all labeled rows. This overwrites any existing output file.
    output_dir.mkdir(parents=True, exist_ok=False)
    d.to_csv(output_dir / "labeled_trajectory.csv", index=False)

    # Write only retained rows, including their recalculated predecessor fields.
    kept.to_csv(output_dir / "retained_trajectory.csv", index=False)
    if pbar is not None:
        pbar.update(1)

    # 10-second coverage only for observed bins; no assumption of a measurement in
    # empty intervals.
    # Floor original event timestamps to 10-second bins and count input rows,
    # retained rows and any timing-proxy flags. Mark bins with no retained rows.
    # Only bins containing input rows are represented. Bad timestamps and no
    # independent correctness check prevent a real-world 10-second guarantee.
    d["bin10"] = t.dt.floor("10s")
    b = d.groupby("bin10").agg(
        records=("step", "size"),
        kept=("suspicious", lambda x: (~x).sum()),
        time_uncertain=("time_unreliable_proxy", "max"),
    )
    b["all_suspicious"] = b.kept.eq(0)
    b.to_csv(output_dir / "coverage_10_seconds.csv")

    # Chronological 70/30 split. Candidate selection uses labels only in the
    # training block.
    # Split rows in their existing file order: first 70% for rule selection,
    # last 30% for evaluation. Full-sequence labels already use future context,
    # possibly across this split, so this is not independent validation.
    split = int(n * 0.7)
    train = d.iloc[:split]
    test = d.iloc[split:]
    cols = [
        "rat_id",
        "network",
        "cell_updated_flag",
        "device_interface_type",
        "server",
        "application_name",
        "message_name",
        "apn_name",
        "rat_network_mismatch",
    ]

    candidates = []
    # For each listed original or quality attribute, generate single-value rules.
    for c in cols:
        # Represent missing values explicitly as <missing>, then convert to
        # strings.
        vals = train[c].fillna("<missing>").astype(str)
        # Count training rows for each value of this attribute.
        for v, count in vals.value_counts().items():
            # Keep single-value candidate rules supported by at least 25 training
            # rows.
            if count >= 25:
                candidates.append(((c, str(v)),))

    # Rank single rules by training precision, breaking ties by match count;
    # retain the top 35 as candidates for two-attribute combinations.
    singles = sorted(
        candidates,
        key=lambda r: (stats(train, r)["precision"], stats(train, r)["matched"]),
        reverse=True,
    )[:35]

    # Enumerate unordered pairs of those selected single rules.
    for a, b2 in itertools.combinations(singles, 2):
        # Only combine conditions on different attributes.
        if a[0][0] != b2[0][0]:
            # A combined exclusion rule requires both conditions to match.
            rule = a + b2
            # Keep combinations with at least 25 matching training rows.
            if stats(train, rule)["matched"] >= 25:
                candidates.append(rule)

    # Collect comparison results for eligible single and paired rules.
    rows = []

    # Measure each candidate on training and later holdout rows.
    for rule in candidates:

        # Calculate training agreement counts and rates.
        tr = stats(train, rule)

        # Skip any candidate with fewer than 25 training matches.
        if tr["matched"] < 25:
            continue

        # Record a readable rule and both training and holdout statistics.
        te = stats(test, rule)
        rows.append(
            {
                "rule": " AND ".join(f"{c}={v}" for c, v in rule),
                **{"train_" + k: v for k, v in tr.items()},
                **{"test_" + k: v for k, v in te.items()},
            },
        )

    # Rank by training precision and support, then save candidate_filters.csv.
    # The holdout was not used to rank rules, but is not independent truth.
    filters = pd.DataFrame(rows).sort_values(["train_precision", "train_matched"], ascending=False)
    filters.to_csv(output_dir / "candidate_filters.csv", index=False)
    if pbar is not None:
        pbar.update(1)

    parts = []

    # Sample examples of return patterns, large jumps, overlapping areas,
    # long gaps, uncertain timing and non-suspicious records. Strata can overlap.
    for label, mask2 in [
        ("isolated_return", d.isolated_return),
        ("repeated_excursion", d.repeated_excursion),
        ("large_jump", d.large_spatial_discontinuity),
        ("overlap", d.prev_area_overlap.eq(True)),
        ("long_gap", d.time_long_gap),
        ("time_uncertain", d.time_unreliable_proxy),
        ("other", ~d.suspicious),
    ]:
        # Choose up to eight per stratum with random seed 19 and mark the stratum.
        sample = (
            d[mask2].sample(n=min(8, int(mask2.sum())), random_state=19).copy()
        )
        sample.insert(0, "review_stratum", label)
        parts.append(sample)

    # Drop repeated steps, label all as not independently reviewed, and export.
    review = pd.concat(parts).drop_duplicates("step")
    review["review_verdict"] = "not independently reviewed"
    review.to_csv(output_dir / "review_sample.csv", index=False)

    # Assemble row and episode counts, label/reason totals, timing flags,
    # observed-bin coverage, split boundary and review sample size.
    summary = {
        "rows": n,
        "episodes": N,
        "suspicious": int(d.suspicious.sum()),
        "not_suspicious": int((~d.suspicious).sum()),
        "reasons": d.reason.value_counts().to_dict(),
        "time_uncertain": int(d.time_unreliable_proxy.sum()),
        "observed_10s_bins": len(b),
        "bins_all_suspicious": int(b.all_suspicious.sum()),
        "bins_time_uncertain": int(b.time_uncertain.sum()),
        "split_step": int(test.step.iloc[0]),
        "train_suspicious": int(train.suspicious.sum()),
        "test_suspicious": int(test.suspicious.sum()),
        "review_rows": len(review),
    }

    # Write summary.json and print the summary and top eight training-ranked
    # rules. These results are descriptive of this input and labeling rules.
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )
    if pbar is not None:
        pbar.update(1)

    print(json.dumps(summary, indent=2))
    print(filters.head(8).to_string(index=False))

def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("v1.json"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--radius-multiplier-4g", type=float,
                        help="Default 1; use 2 explicitly for the historical reference.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    paths = config["paths"]
    multiplier = (args.radius_multiplier_4g if args.radius_multiplier_4g is not None
                  else config.get("radius_multiplier_4g", 1.0))
    input_path = args.input or configured_path(paths, "input")
    output_dir = args.output or configured_path(paths, "output")

    require_writable_run(output_dir)
    output_dir = available_output_path(output_dir)
    validate_paths(files={"Labeling input CSV": input_path}, new={"Labeling output directory": output_dir})
    print(f"Labeling output: {output_dir}", flush=True)

    if pbar is not None:
        pbar.update(1)

    build_v1(input_path, output_dir, radius_multiplier_4g=multiplier, pbar=pbar)

if __name__ == "__main__":
    with tqdm(total=4, desc="v1 build", unit="stage") as pbar:
        main(pbar=pbar)
