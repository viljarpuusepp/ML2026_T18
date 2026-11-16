"""Apply the ReachU application allowlist to raw v3 trajectory files."""

from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(r"C:\Run\ut\Machine Learning\ReachU")
ALLOW = {"EMM", "ESM", "S1-AP", "S1-AP-VOICE", "5GMM", "5GSM", "Nsmf", "NG-AP"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input", type=Path, default=ROOT / "Reach-U trajectory cleanup ML project v3"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output directory")
    args.output.mkdir(parents=True)
    paths = sorted(args.input.glob("e_*.csv"))
    if not paths:
        raise ValueError("No trajectory files")
    for path in paths:
        d = pd.read_csv(path, low_memory=False)
        filtered = d.loc[d.application_name.isin(ALLOW)]
        filtered.to_csv(args.output / path.name, index=False)
        print(path.name, "rows", len(d), "retained", len(filtered), flush=True)


if __name__ == "__main__":
    main()
