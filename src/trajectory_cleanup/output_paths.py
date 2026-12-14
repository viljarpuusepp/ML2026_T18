"""Choose a non-overwriting output directory for repeated runs."""

from datetime import datetime
from pathlib import Path


def available_output_path(path):
    """Return path, or a timestamped sibling when path already exists.

    The eventual mkdir must use exist_ok=False to reject concurrent collisions.
    """
    path = Path(path)

    if not path.exists():
        return path

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    candidate = path.with_name(f"{path.name}_{stamp}")
    index = 1

    while candidate.exists():
        candidate = path.with_name(f"{path.name}_{stamp}_{index}")
        index += 1

    return candidate
