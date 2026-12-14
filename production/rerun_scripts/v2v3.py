import subprocess
import sys
from pathlib import Path
from shutil import copy2, copytree, which
from tempfile import TemporaryDirectory


def unpack_dataset(source, name, destination):
    dataset = destination / "dataset"
    if dataset.exists():
        return dataset

    archive = source / "data" / name / "dataset.7z"
    if not archive.is_file():
        archive = source / "artifacts" / name / "dataset.7z"
    if not archive.is_file():
        raise SystemExit(f"Cannot find dataset.7z for {name} under data/ or artifacts/")

    destination.mkdir(parents=True, exist_ok=True)
    print(f"Unpacking {archive}", flush=True)
    with TemporaryDirectory(prefix=".unpack-", dir=destination) as temporary:
        subprocess.run(
            [which("bsdtar") or "tar", "-xkf", str(archive), "-C", temporary],
            check=True,
        )
        extracted = Path(temporary) / "dataset"
        if not (extracted / "dataset_summary.json").is_file():
            raise SystemExit(f"Dataset summary is missing from {archive}")
        extracted.rename(dataset)
    return dataset


def main():
    source = Path.cwd()
    artifacts = Path.home() / "artifacts"
    work = artifacts / "v2-oldscript-replay"
    name = "truth_v2_model_comparison_v3_with_first"
    dataset = unpack_dataset(source, name, artifacts / "v2_comparison_input")

    if not (dataset / "dataset_summary.json").is_file():
        raise SystemExit(f"Dataset summary is missing from {dataset}")

    work.mkdir()
    copy2(source / "pyproject.toml", work)
    copytree(source / "src", work / "src")

    scripts = work / name
    scripts.mkdir()
    for script in (source / name).glob("*.py"):
        copy2(script, scripts)

    output = work / "data" / name
    output.mkdir(parents=True)
    copytree(dataset, output / "dataset")

    for stage in (
        "prepare_features.py",
        "train_models.py",
        "export_results.py",
        "provenance_metrics.py",
        "verify_experiment.py",
        "benchmark_methods.py",
        "make_summary.py",
    ):
        print(f"Running {stage}", flush=True)
        subprocess.run(
            [sys.executable, str(scripts / stage)],
            cwd=work,
            check=True,
        )

    print(f"Output written to {output}")


if __name__ == "__main__":
    main()
