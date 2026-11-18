"""Verify group isolation, row alignment and the label provenance audit."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name


def main():
    meta = json.loads(
        (ROOT / "model_run/model_metadata.json").read_text(encoding="utf8")
    )
    manifest = json.loads((ROOT / "prepared/manifest.json").read_text(encoding="utf8"))
    data = np.load(ROOT / "prepared/features.npz")
    pred = np.load(ROOT / "model_run/oof_predictions.npz")
    summary = json.loads((ROOT / "dataset/dataset_summary.json").read_text(encoding="utf8"))
    assert len(data["truth"]) == summary["rows"] and len(manifest["groups"]) == summary["trajectories"]
    assert np.isin(pred["fold"], [1, 2, 3, 4, 5]).all()
    for fold in meta["folds"]:
        assert not set(fold["training_groups"]) & set(fold["test_groups"])
        assert set(data["row_group"][pred["fold"] == fold["fold"]]) == set(
            fold["test_groups"]
        )
    all_rule = agree = 0
    for group in manifest["boundaries"]:
        a, b = group["row_start"], group["row_end"]
        name = group["trajectory_id"]
        df = pd.read_csv(ROOT / "dataset/sources" / f"{name}.csv", low_memory=False)
        assert df.step.is_unique and np.array_equal(
            df.step.to_numpy(), data["row_step"][a:b]
        )
        rule = df.label_source.eq("truth_v1_rule").to_numpy()
        all_rule += int(rule.sum())
        agree += int((data["v1"][a:b][rule] == data["truth"][a:b][rule]).sum())
    print(
        "PASS: every trajectory assigned a group-isolated fold, source steps match"
    )
    print(
        f"Truth v1 versus its rule-derived reference labels: {agree:,}/{all_rule:,} agree"
    )


if __name__ == "__main__":
    main()
