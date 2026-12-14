"""Verify saved trajectory comparisons for experiments v2 through v5."""
# AI-generated consolidation of the original verification scripts.

import argparse
import hashlib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from tqdm import tqdm

from core.config import configured_path, load_config
from core.file_io import read_arrays, read_json
from core.validation import validate_paths
from trajectory_cleanup.pipelines import metrics

from .constants import BASE_METHODS, EXPERIMENT_DIRS, TREE_METHODS, UNSUPERVISED_METHODS

JSONRecord = dict[str, Any]
ArrayMap = Mapping[str, NDArray[np.generic]]
EXPECTED_V4_V5_ROWS = 535_572
EXPECTED_V4_V5_TRAJECTORIES = 23
EXPECTED_EPISODE_FEATURES = 35
EXPECTED_V4_ISOLATION_FEATURES = 8


class VerificationError(ValueError):
    """A saved result or input failed a verification check."""


def require(condition: bool | np.bool_, message: str) -> None:
    """Raise a verification error when a required condition fails."""
    if not condition:
        raise VerificationError(message)


def verify_folds(
    row_groups: NDArray[np.generic],
    assignments: NDArray[np.generic],
    folds: Sequence[JSONRecord],
    training_key: str = "training_groups",
) -> None:
    """Check that saved fold assignments match disjoint trajectory groups."""
    require(
        np.isin(assignments, [1, 2, 3, 4, 5]).all(),
        "Unexpected fold assignment",
    )
    for fold in folds:
        number = fold["fold"]
        test_groups = set(fold["test_groups"])
        require(
            test_groups.isdisjoint(fold[training_key]),
            f"Fold {number} has groups in both training and test",
        )
        require(
            set(row_groups[assignments == number]) == test_groups,
            f"Fold {number} assignments differ from saved test groups",
        )


def load_run(
    root: Path,
    feature_keys: Sequence[str],
    methods: Sequence[str] = (),
    *,
    unsupervised_run: bool = False,
) -> tuple[JSONRecord, ArrayMap, ArrayMap]:
    """Load prepared features and out-of-fold predictions, then verify folds."""
    run = root / "model_run"

    manifest = read_json(root / "prepared/manifest.json")

    features = read_arrays(
        root / "prepared/features.npz", ("row_step", "row_group", *feature_keys),
    )
    predictions = read_arrays(run / "oof_predictions.npz", ("fold", *methods))

    metadata_file, training_key = (
        ("metadata.json", "train_groups")
        if unsupervised_run
        else ("model_metadata.json", "training_groups")
    )
    metadata = read_json(run / metadata_file)
    verify_folds(
        features["row_group"], predictions["fold"], metadata["folds"], training_key,
    )
    return manifest, features, predictions


def verify_dataset_counts(
    root: Path, manifest: JSONRecord, features: ArrayMap,
) -> None:
    """Check prepared row and trajectory totals against the dataset summary."""
    summary = read_json(root / "dataset/dataset_summary.json")
    require(len(features["truth"]) == summary["rows"], "Dataset row count differs")
    require(
        len(manifest["groups"]) == summary["trajectories"],
        "Trajectory count differs",
    )


def source_frames(
    root: Path,
    manifest: JSONRecord,
    features: ArrayMap,
    columns: Sequence[str] = (),
    *,
    labels: Sequence[tuple[str, str, type[bool] | None]] = (),
    unique_steps: bool = True,
) -> Iterator[tuple[str, slice, pd.DataFrame]]:
    """Yield source frames after checking alignment and any requested labels."""
    usecols = ["step", *columns, *(column for column, _, _ in labels)]
    for boundary in manifest["boundaries"]:
        name = boundary["trajectory_id"]
        rows = slice(boundary["row_start"], boundary["row_end"])
        source = pd.read_csv(
            root / "dataset/sources" / f"{name}.csv", usecols=usecols, low_memory=False,
        )
        steps = source["step"]
        if unique_steps:
            require(steps.is_unique, f"{name}: duplicate steps")
        require(
            np.array_equal(steps.to_numpy(), features["row_step"][rows]),
            f"{name}: source steps differ from prepared rows",
        )
        for column, key, dtype in labels:
            require(
                np.array_equal(
                    source[column].to_numpy(dtype=dtype), features[key][rows],
                ),
                f"{name}: {column} differs from prepared labels",
            )
        yield name, rows, source


def verify_hash(path: Path, expected: str) -> None:
    """Check that an input file matches its recorded SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    require(digest.hexdigest() == expected, f"Input hash differs: {path}")


def verify_metrics(
    table: pd.DataFrame,
    predictions: ArrayMap,
    references: Mapping[str, tuple[NDArray[np.bool_], NDArray[np.bool_]]],
    reference_column: str = "reference",
) -> None:
    """Recompute confusion counts for the saved predictions and references."""
    fields = ["TP", "FP", "FN", "TN"]
    for method, predictions_for_method in predictions.items():
        flags = predictions_for_method.astype(bool)
        for reference, (truth, mask) in references.items():
            context = f"{method} against {reference}"
            matches = (table["method"] == method) & (
                table[reference_column] == reference
            )
            rows = table.loc[matches, fields]
            require(not rows.empty, f"{context}: metrics row is missing")
            calculated = metrics(truth[mask], flags[mask])
            counts = tuple(calculated[field] for field in fields)
            saved = tuple(rows.iloc[0])
            require(counts == saved, f"{context}: calculated {counts}, saved {saved}")


def held_out_metrics(root: Path, filename: str) -> pd.DataFrame:
    """Read only out-of-fold rows from a saved metrics table."""
    metrics = pd.read_csv(root / "results" / filename)
    return metrics.loc[metrics["scope"] == "out_of_fold"]


def verify_v2(root: Path) -> None:
    """Verify V2 folds, source alignment, and rule-label agreement."""
    manifest, features, _ = load_run(root, ("truth", "v1"))
    verify_dataset_counts(root, manifest, features)

    rule_count = agreement_count = 0
    for _, rows, source in source_frames(root, manifest, features, ("label_source",)):
        rule = source["label_source"].eq("truth_v1_rule").to_numpy()
        agreement = features["v1"][rows] == features["truth"][rows]
        rule_count += int(rule.sum())
        agreement_count += int(agreement[rule].sum())

    print("PASS: group-isolated folds and source step alignment.")
    print(
        f"Truth v1 versus its rule-derived reference labels: "
        f"{agreement_count:,}/{rule_count:,} agree",
    )


def verify_v3(root: Path, provenance_root: Path) -> None:
    """Verify V3 labels, direct-manual metrics, and provenance hashes."""
    manifest, features, predictions = load_run(
        root, ("truth", "manual"), BASE_METHODS,
    )
    verify_dataset_counts(root, manifest, features)

    columns = ("label_origin", "v3_added_suspicious")
    labels = (("truth_v3_suspicious", "truth", bool),)
    for name, rows, source in source_frames(
        root, manifest, features, columns, labels=labels,
    ):
        manual = source["label_origin"].eq("manually_labeled").to_numpy()
        require(
            np.array_equal(manual, features["manual"][rows]),
            f"{name}: direct-manual labels differ from prepared labels",
        )
        added = source.loc[source["v3_added_suspicious"], "label_origin"]
        require(
            added.eq("manually_labeled").all(),
            f"{name}: new v3 label lacks manual provenance",
        )

    metrics = held_out_metrics(root, "metrics_by_label_origin.csv")
    verify_metrics(
        metrics,
        {method: predictions[method] for method in BASE_METHODS},
        {
            "direct_manual": (
                features["truth"].astype(bool), features["manual"].astype(bool),
            ),
        },
        reference_column="label_origin",
    )
    audit = pd.read_csv(root / "dataset/input_audit.csv")
    previous_sources = provenance_root / EXPERIMENT_DIRS["v2"] / "dataset/sources"
    labels = provenance_root / "Labeled v3"
    for row in audit.itertuples():
        name = row.trajectory_id
        if name == "Data_track1":
            label_file = labels / "First dataset/ground_truth_v3_labeled.csv"
        else:
            label_file = labels / name / f"{name}_labeled.csv"
        verify_hash(previous_sources / f"{name}.csv", row.old_source_sha256)
        verify_hash(label_file, row.v3_label_sha256)
    print(
        "PASS: group-isolated folds, row alignment, v3 origins, "
        "confusion counts, and input hashes.",
    )


def verify_newer_dataset(manifest: JSONRecord, row_count: int) -> None:
    """Check the archived V4 and V5 row, trajectory, and feature totals."""
    require(row_count == EXPECTED_V4_V5_ROWS, "Expected 535,572 prepared rows")
    require(
        len(manifest["boundaries"]) == EXPECTED_V4_V5_TRAJECTORIES,
        "Expected 23 trajectories",
    )
    require(
        len(manifest["episode_features"]) == EXPECTED_EPISODE_FEATURES,
        "Expected 35 episode features",
    )


def verify_v4(root: Path, provenance_root: Path) -> None:
    """Verify V4 label alignment, coverage, metrics, and input hashes."""
    manifest, features, oof = load_run(
        root,
        ("pattern_label", "transition_label", "v3_available", "v3_manual", "v3_truth"),
        UNSUPERVISED_METHODS,
        unsupervised_run=True,
    )

    full = read_arrays(
        root / "model_run/full_fit_predictions.npz", UNSUPERVISED_METHODS,
    )

    verify_newer_dataset(manifest, len(features["row_step"]))
    require(
        len(manifest["isolation_features"]) == EXPECTED_V4_ISOLATION_FEATURES,
        "Unexpected v4 isolation feature count",
    )
    require(
        manifest["labels_used_as_features"] is False,
        "V4 manifest must exclude labels",
    )

    audit = pd.read_csv(root / "dataset/input_audit.csv")
    coverage = pd.read_csv(root / "results/coverage_10_seconds.csv")
    labels = (
        ("pattern_label", "pattern_label", None),
        ("transition_label", "transition_label", None),
        ("v3_reference_available", "v3_available", bool),
        ("v3_direct_manual", "v3_manual", bool),
    )
    labels_v4 = provenance_root / "Labeled v4"
    coverage_count = 0
    for name, rows, source in source_frames(
        root, manifest, features, ("timestamp",), labels=labels, unique_steps=False,
    ):
        bins = pd.to_datetime(
            source["timestamp"], utc=True, format="mixed", errors="coerce",
        ).dt.floor("10s")
        for scope, decisions in (("out_of_fold", oof), ("full_fit", full)):
            for method in UNSUPERVISED_METHODS:
                flags = decisions[method][rows].astype(bool)
                saved = coverage.loc[
                    (coverage["scope"] == scope)
                    & (coverage["method"] == method)
                    & (coverage["trajectory"] == name)
                ].iloc[0]
                require(
                    int(saved.observed_10s_intervals) == bins.nunique()
                    and int(saved.intervals_with_retained_record)
                    == bins.loc[~flags].nunique(),
                    f"{name}: {scope} coverage differs for {method}",
                )
                coverage_count += 1
        record = audit.loc[audit["trajectory"].eq(name)].iloc[0]
        verify_hash(labels_v4 / "labels_pattern" / f"{name}.csv", record.pattern_sha256)
        verify_hash(
            labels_v4 / "labels_transitions" / f"{name}.csv", record.transitions_sha256,
        )
        verify_hash(
            provenance_root / "Labeled v3" / name / f"{name}_labeled.csv",
            record.v3_sha256,
        )

    all_rows = np.ones(len(features["row_step"]), dtype=bool)
    verify_metrics(
        held_out_metrics(root, "agreement_metrics.csv"),
        {method: oof[method] for method in UNSUPERVISED_METHODS},
        {
            "pattern_label_1": (features["pattern_label"].astype(bool), all_rows),
            "transition_label_1": (features["transition_label"].astype(bool), all_rows),
            "v3_direct_manual": (
                features["v3_truth"].astype(bool), features["v3_manual"].astype(bool),
            ),
        },
    )
    print(
        "PASS: v4 folds, alignment, input hashes, confusion counts, "
        f"and {coverage_count} coverage entries.",
    )


def verify_v5(root: Path, provenance_root: Path) -> None:
    """Verify V5 features, ensemble thresholds, provenance, and metrics."""
    manifest, features, base = load_run(
        root, ("truth", "manual", "v3_truth"), BASE_METHODS,
    )
    ensemble_metadata = read_json(root / "ensemble_run/metadata.json")
    threshold_methods = {
        method for fold in ensemble_metadata["folds"] for method in fold["thresholds"]
    }
    ensemble_keys = {*TREE_METHODS, *threshold_methods}
    ensemble_keys.update(f"{method}_score" for method in threshold_methods)

    ensemble = read_arrays(
        root / "ensemble_run/oof_predictions.npz", ("fold", *sorted(ensemble_keys)),
    )

    feature_names = manifest["episode_features"]
    verify_newer_dataset(manifest, len(features["truth"]))
    require(
        manifest["first_dataset_excluded"],
        "V5 manifest must exclude the first dataset",
    )
    require(
        not any(
            "suspicious" in name or "label" in name or name == "pattern"
            for name in feature_names
        ),
        "V5 feature names contain a label",
    )
    require(
        np.array_equal(base["fold"], ensemble["fold"]), "V5 fold assignments differ",
    )
    verify_folds(features["row_group"], ensemble["fold"], ensemble_metadata["folds"])
    for fold in ensemble_metadata["folds"]:
        number = fold["fold"]
        mask = ensemble["fold"] == number
        for method, threshold in fold["thresholds"].items():
            require(
                np.array_equal(
                    ensemble[method][mask],
                    ensemble[f"{method}_score"][mask] >= threshold,
                ),
                f"Fold {number}: {method} flags differ from thresholded scores",
            )

    audit = pd.read_csv(root / "dataset/input_audit.csv")
    labels = (
        ("truth_v5_suspicious", "truth", bool),
        ("v3_direct_manual", "manual", bool),
    )
    v4_root = provenance_root / EXPERIMENT_DIRS["v4"]
    for name, _, _ in source_frames(root, manifest, features, labels=labels):
        record = audit.loc[audit["trajectory"].eq(name)].iloc[0]
        verify_hash(
            provenance_root / "Labeled v5" / name / f"{name}_labeled.csv",
            record.v5_sha256,
        )
        verify_hash(
            v4_root / "dataset/sources" / f"{name}.csv",
            record.v4_feature_source_sha256,
        )
    verify_hash(
        v4_root / "prepared/features.npz", manifest["v4_feature_arrays_sha256"],
    )

    forest = ensemble["random_forest"]
    boosting = ensemble["hist_gradient_boosting"]
    predictions = {
        **{method: base[method] for method in (*UNSUPERVISED_METHODS, "knn")},
        "random_forest": forest,
        "hist_gradient_boosting": boosting,
        "either_model": forest | boosting,
        "both_models": forest & boosting,
        "truth_v1": base["truth_v1"],
        "reachu": base["reachu"],
    }
    metrics = held_out_metrics(root, "agreement_metrics.csv")
    truth = features["truth"].astype(bool)
    verify_metrics(
        metrics.loc[metrics["fold"].isna()],
        predictions,
        {
            "truth_v5_all": (truth, np.ones(len(truth), dtype=bool)),
            "v3_direct_manual": (
                features["v3_truth"].astype(bool), features["manual"].astype(bool),
            ),
        },
    )
    print(
        "PASS: v5 feature exclusion, folds, thresholds, source hashes, alignment, "
        "and confusion counts.",
    )


def verify_results(
    root: Path,
    version: str,
    provenance_root: Path | None = None,
    *,
    pbar: tqdm | None = None,
) -> None:
    """Run the verification checks for the selected comparison version."""
    if version == "v2":
        verify_v2(root)
    else:
        verifier = {"v3": verify_v3, "v4": verify_v4, "v5": verify_v5}
        verifier[version](root, cast("Path", provenance_root))
    if pbar is not None:
        pbar.update(1)


def main(argv: Sequence[str] | None = None, *, pbar: tqdm | None = None) -> None:
    """Read CLI options and verify the saved comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Override the selected experiment directory.",
    )
    parser.add_argument("--version", required=True, choices=tuple(EXPERIMENT_DIRS))

    parser.add_argument(
        "--provenance-root",
        type=Path,
        help=(
            "Original input directory containing the labeled datasets "
            "and prior experiment inputs."
        ),
    )
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)

    config = args.config or (
        Path("v2_comparison.json") if args.version == "v2" else None
    )
    paths = load_config(config)["paths"] if config else {}
    root = args.root or configured_path(paths, "root")
    provenance_root = args.provenance_root or configured_path(paths, "provenance_root")

    directories = {"Comparison": root}
    if args.version != "v2":
        directories["Provenance"] = provenance_root
    validate_paths(directories=directories)

    if pbar is not None:
        pbar.update(1)

    try:
        verify_results(cast("Path", root), args.version, provenance_root, pbar=pbar)
    except (VerificationError, OSError) as exc:
        parser.exit(1, f"{args.version} verification failed: {exc}\n")


if __name__ == "__main__":
    with tqdm(total=2, desc="Verify results", unit="stage") as pbar:
        main(pbar=pbar)
