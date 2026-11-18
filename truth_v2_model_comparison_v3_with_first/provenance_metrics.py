"""Evaluate model decisions by v3 reference-label origin and trajectory."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from export_results import METHODS, metrics

ROOT = Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name


def main():
    manifest = json.loads((ROOT / "prepared/manifest.json").read_text(encoding="utf8"))
    arrays = np.load(ROOT / "prepared/features.npz")
    y = arrays["truth"].astype(bool)
    origins = []
    for group in manifest["boundaries"]:
        df = pd.read_csv(
            ROOT / "dataset/sources" / f"{group['trajectory_id']}.csv",
            usecols=["step", "label_source"],
            low_memory=False,
        )
        assert len(df) == group["row_end"] - group["row_start"]
        assert np.array_equal(
            df.step.to_numpy(),
            arrays["row_step"][group["row_start"] : group["row_end"]],
        )
        origins.append(df.label_source.to_numpy())
    origins = np.concatenate(origins)
    populations = {
        "all": np.ones(len(y), dtype=bool),
        "direct_manual": origins == "manual_v2",
        "duplicate_resolved": origins == "manual_v2_duplicate_any_suspicious",
        "truth_v1_generated": origins == "truth_v1_rule",
    }
    rows = []
    trajectory = []
    for scope, file in [
        ("out_of_fold", "oof_predictions.npz"),
        ("full_fit", "full_fit_predictions.npz"),
    ]:
        data = np.load(ROOT / "model_run" / file)
        for name in METHODS:
            pred = data[name].astype(bool)
            for origin, mask in populations.items():
                rows.append(
                    {
                        "scope": scope,
                        "method": name,
                        "label_origin": origin,
                        **metrics(y[mask], pred[mask]),
                    }
                )
                for group in manifest["boundaries"]:
                    a, b = group["row_start"], group["row_end"]
                    m = mask[a:b]
                    trajectory.append(
                        {
                            "scope": scope,
                            "trajectory_id": group["trajectory_id"],
                            "method": name,
                            "label_origin": origin,
                            **metrics(y[a:b][m], pred[a:b][m]),
                        }
                    )
    pd.DataFrame(rows).to_csv(ROOT / "results/metrics_by_label_origin.csv", index=False)
    pd.DataFrame(trajectory).to_csv(
        ROOT / "results/metrics_by_trajectory_and_origin.csv", index=False
    )
    rule = populations["truth_v1_generated"]
    v1 = np.load(ROOT / "model_run/oof_predictions.npz")["truth_v1"]
    print(
        "Truth v1 agreement on its own reference labels:",
        int((v1[rule] == y[rule]).sum()),
        "/",
        int(rule.sum()),
    )
    print("Wrote provenance metrics.")


if __name__ == "__main__":
    main()
