"""Break down reference-positive recall by v5 label source and v4 pattern."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.validation import validate_paths
from model_comparisons.constants import V5_METHODS


def write_label_origin_metrics(root):
    output = root / "results/recall_by_label_source.csv"
    validate_paths(directories={"Results directory": output.parent}, new={"Recall CSV": output})

    manifest = json.loads(
        (root / "prepared/manifest.json").read_text(encoding="utf8"))
    arrays = np.load(root / "prepared/features.npz")

    y = arrays["truth"].astype(bool)

    cols = ["step", "v3_label_available", "v3_suspicious", "v4_pattern_suspicious", "v4_pattern"]

    origins = []
    for group in manifest["boundaries"]:

        df = pd.read_csv(
            (root / "dataset/sources" / group["trajectory_id"]).with_suffix(".csv"),
            usecols=cols,
            low_memory=False,
        )

        a, b = group["row_start"], group["row_end"]
        assert np.array_equal(df.step.to_numpy(), arrays["row_step"][a:b])
        origins.append(df)

    d = pd.concat(origins, ignore_index=True)

    available = d.v3_label_available.to_numpy(dtype=bool)
    v3 = d.v3_suspicious.eq(True).to_numpy()
    v4 = d.v4_pattern_suspicious.to_numpy(dtype=bool)
    pattern = d.v4_pattern.fillna("").to_numpy()

    assert np.array_equal(v3 | v4, y)

    cohorts = {
        "v3_and_v4": v3 & v4, "v3_only": v3 & ~v4,
        "v4_only_v3_available": ~v3 & v4 & available, "v4_only_v3_unavailable": v4 & ~ available,
        "pattern_ABA": v4 & (pattern == "ABA"), "pattern_ABBA": v4 & (pattern == "ABBA"), "pattern_ABnA": v4 & (pattern == "ABnA"),
    }

    rows = []

    for scope, file in [("out_of_fold", "oof_predictions.npz"), ("full_fit", "full_fit_predictions.npz")]:
        base = np.load(root / "model_run" / file)
        ens = np.load(root / "ensemble_run" / file)

        if scope == "out_of_fold":
            assert np.array_equal(base["fold"], ens["fold"])

        for name in V5_METHODS:
            pred = (ens["random_forest"] | ens["hist_gradient_boosting"]) if name == "either_model" else ((ens["random_forest"] & ens["hist_gradient_boosting"])
                                                                                                        if name == "both_models" else (ens[name] if name in ["random_forest", "hist_gradient_boosting"] else base[name])).astype(bool)
            for cohort, mask in cohorts.items():
                n = int(mask.sum())
                matched = int((pred & mask).sum())
                rows.append(dict(scope=scope, method=name, cohort=cohort, reference_positive=n,
                            model_flagged=matched, model_not_flagged=n-matched, recall=matched/n if n else np.nan))

    pd.DataFrame(rows).to_csv(output, index=False, mode="x")

    print("Wrote label-source and pattern recall breakdown.")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    write_label_origin_metrics(args.root)

if __name__ == "__main__":
    main()
