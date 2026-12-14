import subprocess
import sys
from pathlib import Path
from shutil import copy2, copytree, which
from tempfile import TemporaryDirectory


def stage_scripts(repo, work, NAME):
    """Copy the original entry points and their shared Python package."""
    work.mkdir(parents=True)
    copy2(repo / "pyproject.toml", work)
    copytree(repo / "src", work / "src")
    scripts = work / NAME
    scripts.mkdir()
    for script in (repo / NAME).glob("*.py"):
        copy2(script, scripts)
    return scripts


def stage_labels(source, target):
    """Restore the Windows line endings recorded by the original label hashes."""
    for label in sorted(source.glob("*/*_labeled.csv")):
        path = target / label.relative_to(source)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = label.read_bytes().replace(b"\r\n", b"\n")
        path.write_bytes(data.replace(b"\n", b"\r\n"))


def relocate(script, *paths):
    """Replace only the original Windows input paths in the copied script."""
    source = script.read_bytes()
    for old, new in paths:
        literal = f"Path(r'{old}')".encode()
        if source.count(literal) != 1:
            raise ValueError(f"{script.name}: expected exactly one original path {old}")
        source = source.replace(literal, f"Path({str(new)!r})".encode())
    script.write_bytes(source)


def run_stages(work, scripts, stages):
    for stage in stages:
        print(f"Running {stage}", flush=True)
        subprocess.run(
            [sys.executable, str(scripts / stage)], cwd=work, check=True,
        )


def unpack_dataset(archive, destination):
    Path(destination).mkdir(parents=True, exist_ok=True)
    print(f"Unpacking {archive}", flush=True)
    # macOS tar and bsdtar can read the original 7z archives.
    subprocess.run(
        [which("bsdtar") or "tar", "-xkf", str(archive), "-C", str(destination)],
        check=True,
    )


def unpack_comparison_input(repo, destination, NAME):
    dataset = destination / "dataset"
    if dataset.exists():
        if not (dataset / "sources").is_dir() or not (dataset / "input_audit.csv").is_file():
            raise ValueError(f"Existing comparison dataset is incomplete: {dataset}")
        print(f"Using existing comparison dataset at {dataset}", flush=True)
        return dataset

    archive = repo / "data" / NAME / "dataset.7z"
    if not archive.is_file():
        archive = repo / "artifacts" / NAME / "dataset.7z"
    if not archive.is_file():
        raise FileNotFoundError(f"Cannot find dataset.7z for {NAME} under data/ or artifacts/")

    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".unpack-", dir=destination) as temporary:
        unpack_dataset(archive, temporary)
        extracted = Path(temporary) / "dataset"
        if not (extracted / "sources").is_dir() or not (extracted / "input_audit.csv").is_file():
            raise ValueError(f"Missing dataset sources or input audit in {archive}")
        extracted.rename(dataset)
    print(f"Archived dataset unpacked to {dataset}", flush=True)
    return dataset
