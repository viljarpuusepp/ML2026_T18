"""Create trajectory-isolated episode features and fixed baseline flags."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from tqdm import tqdm

from core.config import configured_path, load_config
from core.paths import ARTIFACTS_DIR, DATA_DIR
from core.validation import validate_paths

from trajectory_cleanup.cell_features import FEATURES as CELL_FEATURES
from trajectory_cleanup.cell_features import make_context
from trajectory_cleanup.episode_features import (
    FEATURES,
    distance,
    episode_features,
    legacy_episode_features,
)

from trajectory_cleanup.features import DEFAULT_V1_RULES, compile_v1, CLEAN_FEATURES, isolation_features

def prepare_features(
    paths: list[Path], output_dir: Path, version: str, *,
    rules_path: Path | None = None, scratch_dir: Path | None = None, pbar=None) -> None:

    v1_code = compile_v1(version, rules_path)

    if pbar is not None:
        pbar.update(1)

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

    build_episode_features = (legacy_episode_features if version == "v2" else episode_features)

    for group, path in enumerate(paths):
        data = pd.read_csv(path, low_memory=False)
        raw, ep = build_episode_features(data)
        ids = raw.episode_id.to_numpy(dtype=np.int64) - 1
        if len(ep) != int(ids.max()) + 1:
            raise AssertionError("Non-contiguous episode IDs")

        if version != "v2":
            context_raw, context = make_context(data)
            if not np.array_equal(context_raw.episode_id.to_numpy(), raw.episode_id.to_numpy()):
                raise ValueError(f"{path}: cell context episodes differ")
            cell = context.to_numpy(dtype=np.float32)
            unknown = ~np.isfinite(cell)

        if version == "v2":
            episode_x.append(ep[FEATURES].to_numpy(dtype=np.float32))
        else:
            episode_x.append(np.column_stack((ep[FEATURES].to_numpy(dtype=np.float32), np.where(unknown, 0, cell), unknown.astype(np.float32))))

        isolation_x.append(isolation_features(ep).to_numpy(dtype=np.float32))
        episode_group.append(np.full(len(ep), group, dtype=np.int16))
        row_episode.append(ids.astype(np.int32) + offset)
        row_group.append(np.full(len(data), group, dtype=np.int16))
        row_step.append(data.step.to_numpy(dtype=np.int64))

        if version == "v2":
            row_truth.append(data.truth_v2_suspicious.to_numpy(dtype=bool))
        else:
            row_truth.append(data.truth_v3_suspicious.to_numpy(dtype=bool))

        row_manual.append(data.label_origin.eq("manually_labeled").to_numpy())
        keep = data.cell_updated_flag.isna() & data.apn_name.ne("ims")
        reachu.append((~keep).to_numpy())

        # The rule script creates its own suspicious column. Avoid a merge
        # collision with the supplied v3 reference label of the same name.
        with TemporaryDirectory(prefix="v1-", dir=scratch_dir or output_dir) as temp:
            scratch = Path(temp)
            v1_input = scratch / "input.csv"
            data.drop(columns=["suspicious"], errors="ignore").to_csv(v1_input, index=False)
            scope = {"INPUT_PATH": v1_input, "SCRATCH": scratch}
            exec(v1_code, scope)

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
            },
        )
        row_offset += len(data)
        offset += len(ep)
        print(
            f"{group + 1}/{len(paths)} {path.stem}: {len(data):,} rows, {len(ep):,} episodes",
            flush=True,
        )
    if pbar is not None:
        pbar.update(1)

    np.savez(
        output_dir / "features.npz",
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

    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "groups": groups,
                "boundaries": boundaries,
                "episode_features": (FEATURES + CELL_FEATURES + [name + "_unknown" for name in CELL_FEATURES]) if version != "v2" else FEATURES,
                "isolation_features": CLEAN_FEATURES,
                "v1_radius_multiplier": 1.0,
            },
            indent=2,
        ),
        encoding="utf8",
    )
    if pbar is not None:
        pbar.update(1)

    print(f"Prepared {row_offset:,} rows and {offset:,} episodes.", flush=True)

def main(argv=None, *, pbar=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    config = args.config or (Path("v2_comparison.json") if args.version == "v2" else None)
    paths = load_config(config)["paths"] if config else {}
    root = args.root or configured_path(paths, "root")
    input_root = root or DATA_DIR / args.version
    output_root = root or ARTIFACTS_DIR / args.version
    dataset = args.dataset or configured_path(paths, "dataset") or input_root / "dataset"
    output_dir = args.output or configured_path(paths, "prepared") or output_root / "prepared"
    rules_path = configured_path(paths, "v1_rules") or DEFAULT_V1_RULES
    scratch_dir = configured_path(paths, "scratch")

    sources = dataset / "sources"
    directories = {"Dataset sources": sources}
    if scratch_dir is not None:
        directories["Scratch"] = scratch_dir
    validate_paths(
        files={"Truth v1 rules": rules_path},
        directories=directories,
        new={"Preparation directory": output_dir},
    )

    paths_s = sorted(sources.glob("*.csv"))

    if not paths_s:
        raise ValueError("No assembled source files")

    output_dir.mkdir(parents=True, exist_ok=False)

    if pbar is not None:
        pbar.update(1)

    prepare_features(
        paths_s, output_dir, args.version,
        rules_path=rules_path, scratch_dir=scratch_dir, pbar=pbar,
    )

if __name__ == "__main__":
    with tqdm(total=4, desc="Prepare features", unit="stage") as pbar:
        main(pbar=pbar)
