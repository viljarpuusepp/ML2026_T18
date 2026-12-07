"""Reproduce the Truth v3 ROC comparison from saved out-of-fold predictions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import auc, roc_curve


METHODS = [
    (
        "hist_gradient_boosting", "Histogram gradient boosting",
        "#007570", "D", (0.50, 0.825, 0.95),
    ),
    ("random_forest", "Random forest", "#3767a6", "o", (0.50, 0.825, 0.95)),
    ("knn", "KNN", "#8c4aa5", "s", (0.25, 0.50, 0.90)),
    ("isolation_forest", "Isolation Forest", "#ad6a1a", "P", (0.45, 0.50, 0.55)),
    ("either_model", "Either tree model", "#b84936", "^", ()),
    ("both_models", "Both tree models", "#79377a", "v", ()),
    ("truth_v1", "Truth v1 rules", "#555b63", "+", ()),
    ("reachu", "ReachU filter", "#8c4b26", "X", ()),
    ("rare_cluster", "Rare cluster", "#637d28", "<", ()),
]


def read_boundaries(root):
    path = root / "prepared/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    return {
        item["trajectory_id"]: slice(item["row_start"], item["row_end"])
        for item in manifest["boundaries"]
    }


def load_inputs(root):
    """Align saved base and ensemble predictions by trajectory and step."""
    ensemble_root = root / "truth_v3_ensemble_experiment"
    base_root = root / "truth_v3_model_comparison"
    ensemble_bounds = read_boundaries(ensemble_root)
    base_bounds = read_boundaries(base_root)
    with (
        np.load(ensemble_root / "prepared/data.npz") as ensemble_data,
        np.load(base_root / "prepared/features.npz") as base_data,
    ):
        truth = ensemble_data["truth"].astype(bool)
        ensemble_steps = ensemble_data["row_step"]
        base_steps = base_data["row_step"]
        base_truth = base_data["truth"].astype(bool)
        base_indices = np.full(len(truth), -1, dtype=int)
        for trajectory, dest in ensemble_bounds.items():
            source = base_bounds[trajectory]
            steps = base_steps[source]
            positions = {step: source.start + i for i, step in enumerate(steps)}
            if len(positions) != len(steps) or len(np.unique(ensemble_steps[dest])) != len(steps):
                raise ValueError(f"Duplicate or missing steps in {trajectory}.")
            base_indices[dest] = [positions[step] for step in ensemble_steps[dest]]
        if (base_indices < 0).any() or not np.array_equal(base_truth[base_indices], truth):
            raise ValueError("Truth v3 labels or trajectory boundaries do not match.")

    with (
        np.load(base_root / "model_run/oof_predictions.npz") as base,
        np.load(ensemble_root / "model_run/oof_predictions.npz") as trees,
    ):
        for fold in (base["fold"][base_indices], trees["fold"]):
            if not np.isin(fold, np.arange(1, 6)).all():
                raise ValueError("Missing out-of-fold predictions.")
        scores = {
            "knn": base["knn_score"][base_indices],
            "isolation_forest": base["isolation_score"][base_indices],
            "random_forest": trees["random_forest_score"],
            "hist_gradient_boosting": trees["hist_gradient_boosting_score"],
        }
        flags = {
            method: base[method][base_indices].astype(bool)
            for method in ("knn", "isolation_forest", "rare_cluster", "truth_v1", "reachu")
        }
        rf = trees["random_forest"].astype(bool)
        hgb = trees["hist_gradient_boosting"].astype(bool)
        flags.update(random_forest=rf, hist_gradient_boosting=hgb,
                     either_model=rf | hgb, both_models=rf & hgb)
        for method in ("truth_v1", "reachu"):
            if not np.array_equal(flags[method], trees[method].astype(bool)):
                raise ValueError(f"The two experiments disagree on {method}.")
    if len(ensemble_bounds) != 23 or len(truth) != 449045 or truth.sum() != 10095:
        raise ValueError("Expected the saved 23-trajectory Truth v3 population.")
    rows = {}
    for method, flagged in flags.items():
        rows[method] = {
            "TP": np.count_nonzero(truth & flagged),
            "FP": np.count_nonzero(~truth & flagged),
            "FN": np.count_nonzero(truth & ~flagged),
            "TN": np.count_nonzero(~truth & ~flagged),
        }
    return truth, scores, rows


def plot_roc(truth, scores, rows, output):
    """Draw score-based curves and the original decisions for all methods."""
    fig, (ax, table) = plt.subplots(
        1, 2, figsize=(14, 7.8), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(left=.085, right=.97, top=.81, bottom=.28, wspace=.16)
    fig.text(.085, .925, "Truth v3 ROC comparison", fontsize=25,
             fontweight="bold", color="#172c3a")
    fig.text(.085, .873, "Five held-out folds  /  23 trajectories  /  449,045 records",
             fontsize=12, color="#415464")
    ax.set(
        xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate (FPR)",
        ylabel="True positive rate (TPR)",
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(alpha=.22)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#a1aab2", lw=1)

    handles, threshold_rows, colors = [], [], []
    negative = ~truth
    for key, label, color, marker, cutoffs in METHODS:
        row = rows[key]
        tp, fp, fn, tn = (int(row[name]) for name in ("TP", "FP", "FN", "TN"))
        if tp + fn != truth.sum() or fp + tn != negative.sum():
            raise ValueError(f"{label} uses a different evaluation population.")
        legend_label = label
        if key in scores:
            score = scores[key]
            if score.shape != truth.shape or not np.isfinite(score).all():
                raise ValueError(f"Invalid scores for {label}.")
            fpr, tpr, _ = roc_curve(truth, score)
            area = auc(fpr, tpr)
            print(f"{label}: ROC AUC {area:.5f}")
            ax.plot(fpr, tpr, color=color, lw=2.15)
            legend_label += f"  (AUC {area:.3f})"
            for index, threshold in enumerate(cutoffs):
                flagged = score >= threshold
                false_rate = flagged[negative].mean()
                true_rate = flagged[truth].mean()
                threshold_rows.append([
                    label if index == 0 else "", f"{threshold:.3f}",
                    f"{false_rate:.2%}", f"{true_rate:.2%}",
                ])
                colors.append(color)

        ax.scatter(fp / (fp + tn), tp / (tp + fn), color=color,
                   marker=marker, s=66, linewidth=.9, zorder=6)
        handles.append(Line2D(
            [], [], color=color, marker=marker, markersize=7, lw=1.8,
            linestyle="-" if key in scores else "None", label=legend_label,
        ))

    table.axis("off")
    table.text(0, 1.025, "Selected score thresholds", fontsize=15,
               fontweight="bold", color="#172c3a", transform=table.transAxes)
    grid = table.table(
        cellText=threshold_rows, colLabels=["Method", "Threshold", "FPR", "TPR"],
        colWidths=[.49, .18, .165, .165], cellLoc="right", colLoc="right",
        bbox=[0, 0, 1, .97],
    )
    grid.auto_set_font_size(False)
    grid.set_fontsize(9.4)
    for (row, col), cell in grid.get_celld().items():
        cell.set_edgecolor("white")
        band_color = "#f0f5f5" if (row - 1) // 3 % 2 == 0 else "white"
        cell.set_facecolor("#e1ebee" if row == 0 else band_color)
        if col == 0:
            cell.get_text().set_ha("left")
        if row == 0 or (col == 0 and (row - 1) % 3 == 0):
            cell.set_text_props(
                weight="bold", color="#172c3a" if row == 0 else colors[row - 1]
            )
    fig.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(.075, .096), ncol=3,
        frameon=False, fontsize=10, columnspacing=2,
        title="Markers show the original decisions for all nine methods",
    )
    fig.text(
        .085, .063, "Curves sweep one cutoff across pooled held-out scores. "
        "The base and tree runs used separate held-out folds.",
        fontsize=9.5, color="#415464",
    )
    fig.text(
        .085, .036, "Positive means suspicious under the full v3 label set. "
        "The dashed diagonal shows equal TPR and FPR.",
        fontsize=9.5, color="#415464",
    )
    fig.savefig(output, dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root", type=Path, default=Path(__file__).resolve().parent.parent,
        help="ReachU project folder containing both Truth v3 experiment folders.",
    )
    parser.add_argument("--output", type=Path, help="PNG destination.")
    args = parser.parse_args()
    output = args.output or args.results_root / "truth_v3_model_comparison/truth_v3_all_models_roc.png"
    truth, scores, rows = load_inputs(args.results_root)
    plot_roc(truth, scores, rows, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
