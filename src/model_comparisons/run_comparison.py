"""Run the refactored V2, V3, V4, or V5 comparison."""

import argparse
import subprocess
import sys
from pathlib import Path
from shutil import copytree, which
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from tqdm import tqdm

from core.config import configured_path, load_config
from core.validation import require_writable_run, validate_paths
from model_comparisons.constants import EXPERIMENT_DIRS


def unpack_archive(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [which("bsdtar") or "tar", "-xkf", str(archive), "-C", str(destination)],
        check=True,
    )


def stage_provenance(version, provenance, labels_root, archive_root):
    if version == "v5":
        labels = labels_root / "Labeled v5"
        target = provenance / "Labeled v5"
    else:
        labels = labels_root / "GTruth_v3_manual"
        target = provenance / "Labeled v3"
    validate_paths(directories={"Reference labels": labels})
    for source in sorted(labels.glob("*/*_labeled.csv")):
        dest = target / source.relative_to(labels)
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes().replace(b"\r\n", b"\n")
        dest.write_bytes(data.replace(b"\n", b"\r\n"))

    if version == "v4":
        labels_v4 = provenance / "Labeled v4"
        labels_v4.mkdir()
        for name in ("labels_pattern.zip", "labels_transitions.zip"):
            with ZipFile(labels_root / "Labels v4" / name) as archive:
                archive.extractall(labels_v4)
        return

    prior_name = EXPERIMENT_DIRS["v2" if version == "v3" else "v4"]
    prior_archive = archive_root / prior_name
    prior_input = provenance / prior_name
    unpack_archive(prior_archive / "dataset.7z", prior_input)
    if version == "v5":
        copytree(prior_archive / "prepared", prior_input / "prepared")


def stage_archived_inputs(root, dataset, archive, prepared):
    if dataset.is_dir():
        copytree(dataset, root / "dataset")
    else:
        with TemporaryDirectory(prefix=".dataset-", dir=root) as temporary:
            unpack_archive(archive, Path(temporary))
            copytree(Path(temporary) / "dataset", root / "dataset")
    copytree(prepared, root / "prepared")


def comparison_stages(version, root, provenance=None, previous_predictions=None, *, config=None):
    comparison_args = ("--version", version, "--root", root)
    base_training = (
        "models.train_models", "--version", version,
        "--prepared", root / "prepared", "--output", root / "model_run",
    )
    export = ("model_comparisons.export_results", *comparison_args)
    verify = ("model_comparisons.verify_results", *comparison_args)
    if provenance is not None:
        verify = (*verify, "--provenance-root", provenance)
    summary = ("model_comparisons.make_summary", *comparison_args)
    provenance_metrics = ("model_comparisons.metrics.provenance_metrics_v2_v3", *comparison_args)

    if version == "v2":
        return [
            base_training,
            export,
            provenance_metrics,
            verify,
            ("model_comparisons.benchmark_methods", "--config", config, "--root", root),
            summary,
        ]
    if version == "v3":
        stages = [
            base_training,
            export,
            provenance_metrics,
            verify,
        ]
        if previous_predictions is not None:
            summary = (*summary, "--previous-predictions", previous_predictions)
        stages.append(summary)
        return stages
    if version == "v4":
        return [
            ("models.unsupervised.train_unsupervised", "--root", root),
            export,
            summary,
            verify,
        ]
    return [
        base_training,
        ("models.ensembles.train_ensembles", "--root", root),
        export,
        ("model_comparisons.metrics.label_origin_metrics_v5", "--root", root),
        summary,
        verify,
    ]


def preparation_stage(version, root, provenance, cell_context):
    if version == "v3":
        return (
            "create_datasets.build_dataset_v3",
            "--root", root,
            "--v2-sources", provenance / EXPERIMENT_DIRS["v2"] / "dataset/sources",
            "--labels", provenance / "Labeled v3",
            "--base-prepared", cell_context / "prepared",
        )
    if version == "v4":
        return (
            "create_datasets.prepare_data_v4",
            "--root", root,
            "--labels-v4", provenance / "Labeled v4",
            "--labels-v3", provenance / "Labeled v3",
        )
    return (
        "create_datasets.prepare_data_v5",
        "--root", root,
        "--labels", provenance / "Labeled v5",
        "--v4-root", provenance / EXPERIMENT_DIRS["v4"],
    )


def start_index(stages, start, parser):
    if start is None:
        return 0
    names = [module.rsplit(".", 1)[-1] for module, *_ in stages]
    if start not in names:
        parser.error(f"Unknown stage {start!r}. Choose from: {', '.join(names)}")
    return names.index(start)


def run_stage(module, *arguments):
    print(f"Running {module}", flush=True)
    subprocess.run([sys.executable, "-m", module, *map(str, arguments)], check=True)


def run_v2(args, parser, root: Path, config, paths) -> None:
    dataset = root / "dataset"
    source_dataset = args.dataset
    if args.raw is None and args.from_stage is None:
        source_dataset = source_dataset or configured_path(paths, "dataset")
    dataset_archive = (
        configured_path(paths, "dataset_archive")
        if args.raw is None and args.from_stage is None and source_dataset is None
        else None
    )
    raw = args.raw or configured_path(paths, "raw")
    labels = args.labels or configured_path(paths, "labels")
    first_raw = args.first_raw or configured_path(paths, "first_raw")
    first_labels = args.first_labels or configured_path(paths, "first_labels")

    stages = [
        (
            "create_datasets.build_v3_dataset_v2version",
            "--raw", raw, "--labels", labels, "--output", dataset,
        ),
        (
            "create_datasets.add_first_dataset",
            "--dataset", dataset, "--raw", first_raw, "--labels", first_labels,
        ),
        (
            "preprocessing.prepare_features", "--version", "v2", "--config", config,
            "--dataset", dataset, "--output", root / "prepared",
        ),
        *comparison_stages("v2", root, config=config),
    ]
    start = start_index(stages, args.from_stage, parser)
    copy_dataset = (
        (source_dataset is not None or dataset_archive is not None)
        and args.from_stage is None
    )
    if start == 0:
        validate_paths(new={"Comparison directory": root})
        if copy_dataset:
            if source_dataset is not None:
                validate_paths(files={"Assembled first trajectory": source_dataset / "sources/Data_track1.csv"})
                if root.resolve().is_relative_to(source_dataset.resolve()):
                    parser.error("--root must be outside the input dataset directory")
            else:
                validate_paths(files={"Assembled dataset archive": dataset_archive})
        else:
            if raw is None or not any(raw.glob("e_*.csv")):
                parser.error(f"No filtered trajectories in {raw}. Pass --raw or an assembled --dataset.")
            validate_paths(
                files={"First trajectory": first_raw, "First-trajectory labels": first_labels},
                directories={"Trajectory labels": labels},
            )
        root.mkdir(parents=True, exist_ok=False)
    else:
        validate_paths(directories={"Comparison directory": root})

    remaining = stages[2 if copy_dataset else start:]
    with tqdm(total=len(remaining) + copy_dataset, desc="v2 comparison", unit="stage") as progress:
        if copy_dataset:
            if source_dataset is not None:
                print(f"Copying dataset from {source_dataset}", flush=True)
                copytree(source_dataset, dataset)
            else:
                print(f"Restoring dataset from {dataset_archive}", flush=True)
                unpack_archive(dataset_archive, root)
                validate_paths(files={"Assembled first trajectory": dataset / "sources/Data_track1.csv"})
            progress.update(1)
        for module, *arguments in remaining:
            run_stage(module, *arguments)
            progress.update(1)
    print(f"Comparison complete: {root}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v2", "v3", "v4", "v5"), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--root", type=Path, help="Fresh comparison output directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", type=Path, help="Already unpacked archived dataset directory")
    source.add_argument("--raw", type=Path, help="Filtered V2 comparison source CSV directory")
    parser.add_argument("--labels", type=Path, help="V2 trajectory labels directory")
    parser.add_argument("--first-raw", type=Path, help="V2 first trajectory CSV")
    parser.add_argument("--first-labels", type=Path, help="V2 first-trajectory label CSV")
    parser.add_argument("--prepared", type=Path, help="Archived prepared feature directory")
    parser.add_argument("--provenance-root", type=Path, help="Original replay's staged inputs directory")
    parser.add_argument("--cell-context", type=Path, help="Earlier cell_context_unknown_comparison run for V3")
    parser.add_argument("--previous-predictions", type=Path, help="Earlier V3 baseline OOF predictions")
    parser.add_argument("--rebuild-inputs", action="store_true", help="Run the version-specific dataset builder")
    parser.add_argument("--from-stage", help="Resume at a stage such as export_results")
    args = parser.parse_args(argv)

    version = args.version
    default_config = "v2_comparison.json" if version == "v2" else f"{version}_replay.json"
    config = args.config or Path(default_config)
    paths = load_config(config)["paths"]
    root = args.root or configured_path(paths, "root")
    if root is None:
        parser.error("Configure paths.root or pass --root")
    require_writable_run(root)
    if version == "v2":
        return run_v2(args, parser, root, config, paths)

    cell_context = args.cell_context or configured_path(paths, "cell_context")
    previous = args.previous_predictions or configured_path(paths, "previous_predictions")
    if version == "v3" and previous is None and cell_context is not None:
        candidate = cell_context / "model_run/oof_predictions.npz"
        if candidate.is_file():
            previous = candidate
    local_provenance = root / "inputs"
    configured_provenance = configured_path(paths, "provenance_root")
    provenance = args.provenance_root
    if provenance is None:
        if local_provenance.is_dir():
            provenance = local_provenance
        elif configured_provenance is not None and configured_provenance.is_dir():
            provenance = configured_provenance
        else:
            provenance = local_provenance
    create_provenance = provenance == local_provenance and not local_provenance.exists()
    labels_root = configured_path(paths, "labels_root")
    archive_root = configured_path(paths, "archive_root")
    if create_provenance:
        validate_paths(directories={"Labels root": labels_root, "Archive root": archive_root})
    else:
        validate_paths(directories={"Provenance inputs": provenance})
    if args.rebuild_inputs and version == "v3" and cell_context is None:
        parser.error("Rebuilding V3 inputs requires --cell-context")

    stages = comparison_stages(version, root, provenance, previous)
    if args.rebuild_inputs:
        stage = preparation_stage(version, root, provenance, cell_context)
        stages.insert(0, (*stage, "--config", config))

    start = start_index(stages, args.from_stage, parser)
    if version == "v3" and previous is not None:
        validate_paths(files={"Previous OOF predictions": previous})

    copy_inputs = args.from_stage is None and not args.rebuild_inputs
    if args.from_stage is None:
        validate_paths(new={"Comparison root": root})
        if copy_inputs:
            dataset = args.dataset or configured_path(paths, "dataset")
            archive = configured_path(paths, "dataset_archive")
            prepared = args.prepared or configured_path(paths, "prepared")
            if dataset is None or prepared is None:
                parser.error("Configure paths.dataset and paths.prepared or pass those CLI paths")
            if args.dataset is not None and not dataset.is_dir():
                parser.error(f"Dataset directory does not exist: {dataset}")
            files = {
                "Prepared arrays": prepared / "features.npz",
                "Prepared manifest": prepared / "manifest.json",
            }
            if dataset.is_dir():
                validate_paths(directories={"Dataset sources": dataset / "sources"})
            else:
                files["Dataset archive"] = archive
            validate_paths(files=files)
            if any(root.resolve().is_relative_to(source.resolve()) for source in (dataset, prepared)):
                parser.error("The output must be outside the input dataset and prepared directories")
        root.mkdir(parents=True)
    else:
        validate_paths(directories={"Comparison root": root})
        stages = stages[start:]

    if create_provenance:
        print(f"Staging provenance inputs at {provenance}", flush=True)
        stage_provenance(version, provenance, labels_root, archive_root)

    with tqdm(total=len(stages) + copy_inputs, desc=f"{version} comparison", unit="stage") as progress:
        if copy_inputs:
            stage_archived_inputs(root, dataset, archive, prepared)
            progress.update(1)
        for module, *arguments in stages:
            if module == "model_comparisons.make_summary":
                outputs = {"Summary": root / "SUMMARY.md"}
                if version == "v3" and previous is not None:
                    outputs["Previous vs. V3 metrics"] = root / "results/previous_vs_v3_labels.csv"
                validate_paths(new=outputs)
            run_stage(module, *arguments)
            progress.update(1)

    if version == "v3" and previous is None:
        print("Skipped V3 summary because no earlier OOF predictions were supplied.")
    print(f"Comparison complete: {root}", flush=True)


if __name__ == "__main__":
    main()
