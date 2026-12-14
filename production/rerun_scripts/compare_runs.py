"""Write one raw diff file for each pair of experiment runs."""

import argparse
import os
import subprocess
from collections import defaultdict
from pathlib import Path


def group_by_filetype(diff_output, right):
    groups = defaultdict(list)
    right_path = b" and " + os.fsencode(right) + b"/"

    for line in diff_output.splitlines():
        if line.startswith(b"Only in "):
            path = line.rsplit(b": ", 1)[-1]
        elif line.startswith(b"File "):
            path = line.partition(b" is ")[0].removeprefix(b"File ")
        else:
            path, separator, _ = line.partition(right_path)
            if not separator:
                path = b""
        extension = Path(os.fsdecode(path)).suffix.casefold()
        groups[extension].append(line + b"\n")

    extensions = sorted(groups, key=lambda extension: (not extension, extension))
    sections = []
    for extension in extensions:
        heading = b"Extension: " + os.fsencode(extension or "(none)")
        sections.append(heading + b"\n" + b"".join(groups[extension]))
    return b"\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Archived original run")
    parser.add_argument("old_rerun", type=Path, help="New run of the original scripts")
    parser.add_argument("refactored", type=Path, help="Run of the refactored scripts")
    parser.add_argument("output_dir", type=Path, help="New directory for the three diff files")
    args = parser.parse_args()

    archive = args.archive.expanduser().absolute()
    old_rerun = args.old_rerun.expanduser().absolute()
    refactored = args.refactored.expanduser().absolute()
    for run in (archive, old_rerun, refactored):
        if not run.is_dir():
            parser.error(f"Run directory does not exist: {run}")

    output = args.output_dir.expanduser()
    if output.exists() or output.is_symlink():
        parser.error(f"Output already exists: {output}")

    comparisons = (
        ("archive_vs_old_rerun.txt", archive, old_rerun),
        ("archive_vs_refactored.txt", archive, refactored),
        ("old_rerun_vs_refactored.txt", old_rerun, refactored),
    )
    diffs = {}
    for filename, left, right in comparisons:
        result = subprocess.run(
            ["diff", "-rq", "-x", ".DS_Store", str(left), str(right)],
            stdout=subprocess.PIPE,
            env={**os.environ, "LC_ALL": "C"},
        )
        # diff returns 1 for differences and 2 for errors.
        if result.returncode not in (0, 1):
            raise SystemExit(f"diff failed while comparing {left} and {right}")
        diffs[filename] = group_by_filetype(result.stdout, right)

    output.mkdir()
    for filename, content in diffs.items():
        (output / filename).write_bytes(content)


if __name__ == "__main__":
    main()
