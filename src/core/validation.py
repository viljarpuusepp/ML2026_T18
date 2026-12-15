"""Shared checks for input and output paths."""
# AI generated

from collections.abc import Mapping
from pathlib import Path


def _required_path(name: str, path: Path | None) -> Path:
    if path is None:
        raise ValueError(f"{name} path is required")
    return path


def validate_paths(
    *,
    files: Mapping[str, Path | None] | None = None,
    directories: Mapping[str, Path | None] | None = None,
    new: Mapping[str, Path | None] | None = None,
) -> None:
    """Check named input files, input directories, and unused output paths."""
    for name, value in (files or {}).items():
        path = _required_path(name, value)
        if not path.is_file():
            raise FileNotFoundError(f"{name} file not found: {path}")

    for name, value in (directories or {}).items():
        path = _required_path(name, value)
        if not path.is_dir():
            raise FileNotFoundError(f"{name} directory not found: {path}")

    for name, value in (new or {}).items():
        path = _required_path(name, value)
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{name} already exists: {path}")


def require_writable_run(path: Path | None) -> Path:
    """Disallow writing into the repository's original experiment archive."""
    from core.paths import ARTIFACTS_DIR

    path = _required_path("Run output", path)
    if path.resolve().is_relative_to((ARTIFACTS_DIR / "originals").resolve()):
        raise ValueError(
            "Historical artifacts are read-only; use a separate run directory "
            "under artifacts/reruns or pass an external output path."
        )
    return path
