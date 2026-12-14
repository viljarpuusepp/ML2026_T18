"""Replay the original Truth V5 model comparison."""

import argparse
from pathlib import Path
from shutil import copy2, copytree, which
import subprocess
import sys
from tempfile import TemporaryDirectory

from .replay import *

NAME = "truth_v5_model_comparison"
DEFAULT_WORK = Path.home() / "artifacts" / "v5-oldscript-replay"
WINDOWS_ROOT = r"C:\Run\ut\Machine Learning\ReachU"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Extracted original repo")
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK, help="New replay directory")
    parser.add_argument(
        "--v4-root", type=Path,
        help="V4 run with dataset/sources and prepared arrays (default: archived V4 inputs)",
    )
    parser.add_argument(
        "--comparison-input", type=Path,
        help="Directory for the unpacked archived dataset (default: alongside --work)",
    )
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve()
    work = args.work.expanduser().resolve()
    if work.exists() or work.is_symlink():
        parser.error(f"Choose a new replay directory. Already exists: {work}")
    if not (repo / NAME).is_dir() or not (repo / "src").is_dir():
        parser.error(f"Expected the extracted original repository at {repo}")
    labels = repo / "data/Gound truth/Labeled v5"
    old_name = "teammate_v4_unsupervised"
    archived_v4 = repo / "data" / old_name
    v4 = args.v4_root.expanduser().resolve() if args.v4_root else archived_v4
    for path in (v4 / "prepared/features.npz", v4 / "prepared/manifest.json"):
        if not path.is_file():
            parser.error(f"Missing V4 input: {path}")
    if args.v4_root is None:
        if not (archived_v4 / "dataset.7z").is_file():
            parser.error(f"Missing V4 dataset archive: {archived_v4 / 'dataset.7z'}")
    elif not (v4 / "dataset/sources").is_dir():
        parser.error(f"Missing V4 dataset sources: {v4 / 'dataset/sources'}")
    if not labels.is_dir():
        parser.error(f"Missing V5 labels: {labels}")

    comparison_input = (
        args.comparison_input.expanduser().resolve()
        if args.comparison_input else work.parent / "v5_comparison_input"
    )
    unpack_comparison_input(repo, comparison_input, NAME)

    scripts = stage_scripts(repo, work, NAME)
    output = work / "data" / NAME
    output.mkdir(parents=True)
    inputs = work / "inputs"
    inputs.mkdir()
    stage_labels(labels, inputs / "Labeled v5")
    previous = inputs / old_name
    if args.v4_root is None:
        unpack_dataset(archived_v4 / "dataset.7z", previous)
        (previous / "prepared").symlink_to(archived_v4 / "prepared", target_is_directory=True)
    else:
        previous.symlink_to(v4, target_is_directory=True)

    relocate(scripts / "prepare_data.py", (WINDOWS_ROOT, inputs))
    relocate(scripts / "verify_results.py", (WINDOWS_ROOT, inputs))
    run_stages(work, scripts, (
        "prepare_data.py",
        "train_models.py",
        "train_ensembles.py",
        "export_results.py",
        "label_origin_metrics.py",
        "make_summary.py",
        "verify_results.py",
    ))
    print(f"Output written to {output}")


if __name__ == "__main__":
    main()
