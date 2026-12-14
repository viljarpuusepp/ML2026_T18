"""Evaluate model decisions by v3 reference-label origin and trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.validation import validate_paths
from model_comparisons.constants import BASE_METHODS
from trajectory_cleanup.pipelines import metrics

#from model_comparisons.export_results import METHODS, metrics

def write_provenance_metrics(root, by_origin, by_trajectory, version):

    manifest = json.loads((root / "prepared/manifest.json").read_text(encoding="utf8"))
    arrays = np.load(root / "prepared/features.npz")
    y = arrays["truth"].astype(bool)

    origins = []
    added = []

    cols = ["step", "label_source"]
    if version == "v3":
        cols += ["v3_added_suspicious"]

    for group in manifest["boundaries"]:
        df = pd.read_csv(
            (root / "dataset/sources" / group["trajectory_id"]).with_suffix(".csv"),
            usecols=cols,
            low_memory=False,
        )
        a, b = group["row_start"], group["row_end"]

        assert len(df) == b - a
        assert np.array_equal(df.step.to_numpy(), arrays["row_step"][a:b])

        origins.append(df.label_source.to_numpy())
        if version == "v3":
            added.append(df.v3_added_suspicious.to_numpy(dtype=bool))

    origins = np.concatenate(origins)

    populations = {
        "all": np.ones(len(y), dtype=bool),
        "direct_manual": origins == "manual_v2",
        "duplicate_resolved": origins == "manual_v2_duplicate_any_suspicious",
        "truth_v1_generated": origins == "truth_v1_rule",
    }

    if version == "v3":
        populations["direct_manual"] = np.isin(origins, ["manual_v2", "manual_v3_additional"])
        populations["v3_additional_manual"] = np.concatenate(added)
        populations["manual_v2_unchanged"] = origins == "manual_v2"

    rows = []
    trajectory = []

    for scope, file in [("out_of_fold", "oof_predictions.npz"), ("full_fit", "full_fit_predictions.npz")]:
        data = np.load(root / "model_run" / file)

        for method in BASE_METHODS:
            pred = data[method].astype(bool)

            for origin, mask in populations.items():
                rows.append(
                    {
                        "scope": scope,
                        "method": method,
                        "label_origin": origin,
                        **metrics(y[mask], pred[mask]),
                    },
                )

                for group in manifest["boundaries"]:
                    a, b = group["row_start"], group["row_end"]
                    m = mask[a:b]
                    trajectory.append(
                        {
                            "scope": scope,
                            "trajectory_id": group["trajectory_id"],
                            "method": method,
                            "label_origin": origin,
                            **metrics(y[a:b][m], pred[a:b][m]),
                        },
                    )

    pd.DataFrame(rows).to_csv(by_origin, index=False, mode="x")
    pd.DataFrame(trajectory).to_csv(by_trajectory, index=False, mode="x")

    if version == "v2":
        rule = populations["truth_v1_generated"]
        v1 = np.load(root / "model_run/oof_predictions.npz")["truth_v1"]
        print(
            "Truth v1 agreement on its own reference labels:",
            int((v1[rule] == y[rule]).sum()),
            "/",
            int(rule.sum()),
        )
        print("Wrote provenance metrics.")

    else:
        print("Saved per-origin and per-trajectory held-out and full-fit metrics.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v2", "v3"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)

    root = args.root

    by_origin = root / "results/metrics_by_label_origin.csv"
    by_trajectory = root / "results/metrics_by_trajectory_and_origin.csv"

    validate_paths(new={"Label-origin metrics": by_origin, "Trajectory metrics": by_trajectory})

    write_provenance_metrics(root, by_origin, by_trajectory, args.version)

if __name__ == "__main__":
    main()
