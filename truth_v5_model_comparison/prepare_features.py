"""Create trajectory-isolated episode features and fixed baseline flags."""

import sys
from pathlib import Path as _ProjectPath
sys.path.insert(0, str(next(p for p in _ProjectPath(__file__).resolve().parents if (p / "pyproject.toml").is_file()) / "src"))


from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from trajectory_cleanup.episode_features import FEATURES, episode_features, distance
from trajectory_cleanup.cell_features import FEATURES as CELL_FEATURES, make_context

HERE = Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name
CLEAN_FEATURES = [
    "prev_log_center_distance_m",
    "prev_log_gap_s",
    "prev_nonpositive_gap",
    "next_log_center_distance_m",
    "next_log_gap_s",
    "next_nonpositive_gap",
    "log_episode_rows",
    "log_episode_duration_s",
]


def isolation_features(e):
    out = pd.DataFrame(index=e.index)
    for side, offset in (("prev", 1), ("next", -1)):
        other = e.shift(offset)
        dist = distance(e.lat, e.lon, other.lat, other.lon)
        gap = (
            e.start - other.end if side == "prev" else other.start - e.end
        ).dt.total_seconds()
        out[f"{side}_log_center_distance_m"] = np.log1p(dist)
        out[f"{side}_log_gap_s"] = np.log1p(gap.clip(lower=0))
        out[f"{side}_nonpositive_gap"] = (gap <= 0).astype(int)
    out["log_episode_rows"] = np.log1p(e["size"])
    out["log_episode_duration_s"] = np.log1p(
        (e.end - e.start).dt.total_seconds().clip(lower=0)
    )
    return out[CLEAN_FEATURES]


def compile_v1():
    source = (Path(__file__).resolve().parents[1] / "src/trajectory_cleanup/v1_original_rules.txt").read_text(encoding="utf8")
    marker = "# Write all labeled rows."
    if marker not in source:
        raise ValueError("V1 script boundary not found")
    source = source.split(marker, 1)[0]
    a = 'P = Path(r"C:\\Run\\ut\\Machine Learning\\ReachU\\data_mod.csv")'
    b = 'OUT = Path(__file__).resolve().parent / "trajectory_results_network_accuracy"'
    multiplier = 'np.where(d.network.eq("4G"), 2.0, 1.0)'
    if a not in source or b not in source or multiplier not in source:
        raise ValueError("V1 source changed")
    source = (
        source.replace(a, "P = INPUT_PATH", 1)
        .replace(b, "OUT = SCRATCH", 1)
        .replace(multiplier, "np.ones(len(d), dtype=float)", 1)
    )
    # V5 combines ISO and space-separated UTC timestamp strings.
    source = source.replace('pd.to_datetime(d.timestamp, errors="coerce")', 'pd.to_datetime(d.timestamp, errors="coerce", utc=True, format="mixed")', 1)
    source = source.replace('pd.to_datetime(e.start, errors="coerce")', 'pd.to_datetime(e.start, errors="coerce", utc=True, format="mixed")', 1)
    source = source.replace('pd.to_datetime(e.end, errors="coerce")', 'pd.to_datetime(e.end, errors="coerce", utc=True, format="mixed")', 1)
    return compile(source, str(Path(__file__).resolve().parents[1] / "src/trajectory_cleanup/v1_original_rules.txt"), "exec")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset")
    parser.add_argument("--output", type=Path, default=HERE / "prepared")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new preparation directory")
    args.output.mkdir(parents=True)
    paths = sorted((args.dataset / "sources").glob("*.csv"))
    if not paths:
        raise ValueError("No assembled source files")
    v1_code = compile_v1()
    episode_x = []
    isolation_x = []
    episode_group = []
    row_episode = []
    row_group = []
    row_step = []
    row_truth = []
    row_manual = []
    v1 = []
    reachu = []
    groups = []
    boundaries = []
    offset = 0
    row_offset = 0
    for group, path in enumerate(paths):
        data = pd.read_csv(path, low_memory=False)
        raw, ep = episode_features(data)
        ids = raw.episode_id.to_numpy(dtype=np.int64) - 1
        if len(ep) != int(ids.max()) + 1:
            raise AssertionError("Non-contiguous episode IDs")
        context_raw, context = make_context(data)
        if not np.array_equal(context_raw.episode_id.to_numpy(), raw.episode_id.to_numpy()):
            raise ValueError(f"{path}: cell context episodes differ")
        cell = context.to_numpy(dtype=np.float32)
        unknown = ~np.isfinite(cell)
        episode_x.append(np.column_stack((ep[FEATURES].to_numpy(dtype=np.float32), np.where(unknown, 0, cell), unknown.astype(np.float32))))
        isolation_x.append(isolation_features(ep).to_numpy(dtype=np.float32))
        episode_group.append(np.full(len(ep), group, dtype=np.int16))
        row_episode.append(ids.astype(np.int32) + offset)
        row_group.append(np.full(len(data), group, dtype=np.int16))
        row_step.append(data.step.to_numpy(dtype=np.int64))
        row_truth.append(data.truth_v3_suspicious.to_numpy(dtype=bool))
        row_manual.append(data.label_origin.eq("manually_labeled").to_numpy())
        keep = data.cell_updated_flag.isna() & data.apn_name.ne("ims")
        reachu.append((~keep).to_numpy())
        # The rule script creates its own suspicious column. Avoid a merge
        # collision with the supplied v3 reference label of the same name.
        v1_input = args.output / "_v1_input.csv"
        data.drop(columns=["suspicious"], errors="ignore").to_csv(v1_input, index=False)
        scope = {"INPUT_PATH": v1_input, "SCRATCH": args.output}
        try:
            exec(v1_code, scope)
        finally:
            v1_input.unlink(missing_ok=True)
        v1_frame = scope["d"]
        if v1_frame.step.tolist() != data.step.tolist():
            raise AssertionError("V1 changed sequence")
        v1.append(v1_frame.suspicious.to_numpy(dtype=bool))
        groups.append(path.stem)
        boundaries.append(
            {
                "trajectory_id": path.stem,
                "row_start": row_offset,
                "row_end": row_offset + len(data),
                "episode_start": offset,
                "episode_end": offset + len(ep),
            }
        )
        row_offset += len(data)
        offset += len(ep)
        print(
            f"{group + 1}/{len(paths)} {path.stem}: {len(data):,} rows, {len(ep):,} episodes",
            flush=True,
        )
    np.savez(
        args.output / "features.npz",
        episode_x=np.concatenate(episode_x),
        isolation_x=np.concatenate(isolation_x),
        episode_group=np.concatenate(episode_group),
        row_episode=np.concatenate(row_episode),
        row_group=np.concatenate(row_group),
        row_step=np.concatenate(row_step),
        truth=np.concatenate(row_truth),
        manual=np.concatenate(row_manual),
        v1=np.concatenate(v1),
        reachu=np.concatenate(reachu),
    )
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "groups": groups,
                "boundaries": boundaries,
                "episode_features": FEATURES + CELL_FEATURES + [name + "_unknown" for name in CELL_FEATURES],
                "isolation_features": CLEAN_FEATURES,
                "v1_radius_multiplier": 1.0,
            },
            indent=2,
        ),
        encoding="utf8",
    )
    print(f"Prepared {row_offset:,} rows and {offset:,} episodes.", flush=True)


if __name__ == "__main__":
    main()
