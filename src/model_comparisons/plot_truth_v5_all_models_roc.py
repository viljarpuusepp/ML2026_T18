"""Reproduce the Truth v5 ROC comparison from saved out-of-fold predictions."""

import argparse
import csv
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
        "#007570", "D", (0.25, 0.575, 0.90),
    ),
    ("random_forest", "Random forest", "#3767a6", "o", (0.25, 0.575, 0.90)),
    ("knn", "KNN", "#8c4aa5", "s", (0.25, 0.50, 0.90)),
    ("isolation_forest", "Isolation Forest", "#ad6a1a", "P", (0.45, 0.50, 0.55)),
    ("either_model", "RF or HGB (OR)", "#b84936", "^", ()),
    ("both_models", "RF and HGB (AND)", "#79377a", "v", ()),
    ("truth_v1", "Truth v1 rules", "#555b63", "+", ()),
    ("reachu", "ReachU filter", "#8c4b26", "X", ()),
    ("rare_cluster", "Rare cluster", "#637d28", "<", ()),
]


def load_inputs(root):
    """Read the reference labels, scores and reported operating points."""
    with np.load(root / "prepared/features.npz") as data:
        truth = data["truth"].astype(bool)
    with (
        np.load(root / "model_run/oof_predictions.npz") as base,
        np.load(root / "ensemble_run/oof_predictions.npz") as trees,
    ):
        if not np.array_equal(base["fold"], trees["fold"]):
            raise ValueError("The prediction files have different fold assignments.")
        scores = {
            "knn": base["knn_score"],
            "isolation_forest": base["isolation_score"],
            "random_forest": trees["random_forest_score"],
            "hist_gradient_boosting": trees["hist_gradient_boosting_score"],
        }
    with (root / "results/agreement_metrics.csv").open(
        newline="", encoding="utf-8-sig"
    ) as file:
        rows = {
            row["method"]: row
            for row in csv.DictReader(file)
            if row["scope"] == "out_of_fold"
            and row["reference"] == "truth_v5_all"
            and not row["fold"]
        }
    if len(truth) != 535572 or truth.sum() != 194204 or len(rows) != len(METHODS):
        raise ValueError("Expected the saved 23-trajectory Truth v5 comparison.")
    return truth, scores, rows


def plot_roc(truth, scores, rows, output, *, transparent=False):
    """Draw score-based curves and the original decisions for all methods."""
    fig, (ax, table) = plt.subplots(
        1, 2, figsize=(14, 7.8), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(left=.085, right=.97, top=.81, bottom=.28, wspace=.16)
    fig.text(.085, .925, "Truth v5 ROC comparison", fontsize=25,
             fontweight="bold", color="#172c3a")
    fig.text(.085, .873, "Five held-out folds  /  23 trajectories  /  535,572 records",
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
        shaded = (row - 1) // 3 % 2 == 0
        if transparent:
            cell.set_edgecolor("none")
            cell.set_facecolor((.35, .50, .55, .22 if row == 0 else .10 if shaded else 0))
        else:
            cell.set_edgecolor("white")
            cell.set_facecolor("#e1ebee" if row == 0 else "#f0f5f5" if shaded else "white")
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
        .085, .069, "Curves sweep one cutoff across pooled held-out scores. "
        "The original decisions can use different thresholds by fold.",
        fontsize=9.5, color="#415464",
    )
    fig.text(
        .085, .045, "Positive means suspicious under Truth v5. "
        "The dashed diagonal shows equal TPR and FPR.",
        fontsize=9.5, color="#415464",
    )
    fig.text(
        .085, .021, "Isolation Forest is a standalone baseline, not part of either ensemble.",
        fontsize=9.5, color="#415464",
    )
    fig.savefig(output, dpi=190, transparent=transparent,
                facecolor="none" if transparent else "white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root", type=Path, required=True,
        help="Folder containing prepared, model_run, ensemble_run and results.",
    )
    parser.add_argument("--output", type=Path, help="PNG destination.")
    parser.add_argument("--transparent", action="store_true", help="Use a transparent background.")
    args = parser.parse_args()
    output = args.output or args.results_root / (
        "truth_v5_all_models_roc_transparent.png" if args.transparent
        else "truth_v5_all_models_roc.png"
    )
    truth, scores, rows = load_inputs(args.results_root)
    plot_roc(truth, scores, rows, output, transparent=args.transparent)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
