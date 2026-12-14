"""Replay the original Truth V3 model comparison."""

import argparse
from pathlib import Path
from shutil import copy2, copytree, which
import subprocess
import sys
from tempfile import TemporaryDirectory

from .replay import *

NAME = "truth_v3_model_comparison"
DEFAULT_WORK = Path.home() / "artifacts" / "v3-oldscript-replay"
WINDOWS_ROOT = r"C:\Run\ut\Machine Learning\ReachU"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Extracted original repo")
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK, help="New replay directory")
    parser.add_argument(
        "--cell-context", type=Path,
        help="Earlier cell_context_unknown_comparison run with prepared arrays and OOF predictions",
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
    data = repo / "data"
    labels = data / "Gound truth/GTruth_v3_manual"
    old_name = "truth_v2_model_comparison_v3_with_first"
    old_archive = data / old_name / "dataset.7z"
    archive = data / NAME
    context = args.cell_context.expanduser().resolve() if args.cell_context else None
    required = [old_archive, labels / "First dataset/ground_truth_v3_labeled.csv"]
    if context is None:
        required.extend([
            archive / "prepared/features.npz",
            archive / "prepared/manifest.json",
        ])
    else:
        required.extend([
            context / "prepared/features.npz",
            context / "prepared/manifest.json",
            context / "model_run/oof_predictions.npz",
        ])
    for path in required:
        if not path.is_file():
            parser.error(f"Missing input: {path}")

    comparison_input = (
        args.comparison_input.expanduser().resolve()
        if args.comparison_input else work.parent / "v3_comparison_input"
    )
    archived_dataset = unpack_comparison_input(repo, comparison_input, NAME)

    scripts = stage_scripts(repo, work, NAME)
    output = work / "data" / NAME
    inputs = work / "inputs"
    previous = inputs / old_name
    unpack_dataset(old_archive, previous)
    stage_labels(labels, inputs / "Labeled v3")
    relocate(scripts / "verify_results.py", (WINDOWS_ROOT, inputs))

    stages = []
    if context is None:
        print("Using archived V3 dataset and prepared features.", flush=True)
        copytree(archived_dataset, output / "dataset")
        copytree(archive / "prepared", output / "prepared")
    else:
        output.mkdir(parents=True)
        (inputs / "cell_context_unknown_comparison").symlink_to(context, target_is_directory=True)
        relocate(scripts / "build_dataset.py", (WINDOWS_ROOT, inputs))
        relocate(
            scripts / "make_summary.py",
            (WINDOWS_ROOT + r"\cell_context_unknown_comparison\model_run\oof_predictions.npz",
             context / "model_run/oof_predictions.npz"),
        )
        stages.append("build_dataset.py")

    stages.extend(["train_models.py", "export_results.py", "provenance_metrics.py", "verify_results.py"])
    if context is not None:
        stages.append("make_summary.py")
    run_stages(work, scripts, stages)

    if context is None:
        print("Skipped make_summary.py. It requires the earlier run passed via --cell-context.")
    print(f"Output written to {output}")


if __name__ == "__main__":
    main()
