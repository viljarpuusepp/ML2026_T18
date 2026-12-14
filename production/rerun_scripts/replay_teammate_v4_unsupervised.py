"""Replay the original teammate V4 unsupervised comparison."""

import argparse
from pathlib import Path
from shutil import copy2, copytree, which
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .replay import *

NAME = "teammate_v4_unsupervised"
DEFAULT_WORK = Path.home() / "artifacts" / "v4-oldscript-replay"
WINDOWS_ROOT = r"C:\Run\ut\Machine Learning\ReachU"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Extracted original repo")
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK, help="New replay directory")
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
    ground_truth = repo / "data/Gound truth"
    labels_v3 = ground_truth / "GTruth_v3_manual"
    archives = ground_truth / "Labels"
    for path in (archives / "labels_pattern.zip", archives / "labels_transitions.zip"):
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    if not labels_v3.is_dir():
        parser.error(f"Missing V3 labels: {labels_v3}")

    comparison_input = (
        args.comparison_input.expanduser().resolve()
        if args.comparison_input else work.parent / "v4_comparison_input"
    )
    unpack_comparison_input(repo, comparison_input, NAME)

    scripts = stage_scripts(repo, work, NAME)
    output = work / "data" / NAME
    output.mkdir(parents=True)
    inputs = work / "inputs"
    labels_v4 = inputs / "Labeled v4"
    labels_v4.mkdir(parents=True)
    stage_labels(labels_v3, inputs / "Labeled v3")
    for name in ("labels_pattern", "labels_transitions"):
        with ZipFile(archives / f"{name}.zip") as archive:
            archive.extractall(labels_v4)

    relocate(scripts / "prepare_data.py", (WINDOWS_ROOT, inputs))
    relocate(
        scripts / "verify_results.py",
        (WINDOWS_ROOT + r"\Labeled v4", labels_v4),
        (WINDOWS_ROOT + r"\Labeled v3", inputs / "Labeled v3"),
    )
    run_stages(work, scripts, (
        "prepare_data.py",
        "train_unsupervised.py",
        "export_evaluate.py",
        "make_summary.py",
        "verify_results.py",
    ))
    print(f"Output written to {output}")


if __name__ == "__main__":
    main()
