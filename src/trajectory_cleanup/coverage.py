"""Calculate timestamp coverage from saved model predictions and source records."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("rare_cluster", "isolation_forest", "knn", "truth_v1", "reachu")


def write_coverage(root):
    manifest = json.loads((root / "prepared/manifest.json").read_text())
    predictions = {
        "out_of_fold": np.load(root / "model_run/oof_predictions.npz"),
        "full_fit": np.load(root / "model_run/full_fit_predictions.npz"),
    }

    coverage = []

    for group in manifest["boundaries"]:
        name = group["trajectory_id"]
        start, end = group["row_start"], group["row_end"]
        frame = pd.read_csv(root / "dataset/sources" / f"{name}.csv", low_memory=False)
        times = pd.to_datetime(
            frame.timestamp, format="mixed", utc=True, errors="coerce",
        )
        bins = times.dt.floor("10s")
        # A nonpositive sequence gap is an indicator, not proof of a wrong clock.
        timing_flag = (times.diff().dt.total_seconds() <= 0) | times.isna()
        populations = {
            "all_labels": np.ones(len(frame), dtype=bool),
            "manual_labels_only": frame.label_origin.eq("manually_labeled").to_numpy(),
        }

        for scope, data in predictions.items():

            for method in METHODS:
                pred = data[method][start:end].astype(bool)

                for population, mask in populations.items():
                    observed = bins.loc[mask].nunique()
                    kept = bins.loc[mask & ~pred].nunique()
                    coverage.append(
                        {
                            "trajectory_id": name,
                            "scope": scope,
                            "method": method,
                            "population": population,
                            "observed_10s_intervals": observed,
                            "intervals_with_retained_record": kept,
                            "intervals_without_retained_record": observed - kept,
                            "intervals_with_nonpositive_sequence_gap": bins.loc[
                                mask & timing_flag
                            ].nunique(),
                            "missing_or_invalid_timestamps": int(
                                (times.isna() & mask).sum(),
                            ),
                            "records": int(mask.sum()),
                            "retained_records": int((mask & ~pred).sum()),
                        },
                    )

    pd.DataFrame(coverage).to_csv(root / "results/coverage_10_seconds.csv", index=False)
    print("Wrote coverage for manual and all-label populations")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Experiment data directory")
    write_coverage(parser.parse_args().root)
