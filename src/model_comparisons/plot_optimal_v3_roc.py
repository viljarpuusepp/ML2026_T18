"""Plot held-out ROC curves and actual decisions for the selected Truth v3 comparison."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

METHODS = (
    ("hist_gradient_boosting", "Histogram Gradient Boosting", "#087b78", "D"),
    ("random_forest", "Random Forest", "#3767a6", "o"),
    ("knn", "KNN", "#8c4aa5", "s"),
    ("isolation_forest", "Isolation Forest", "#ad6a1a", "P"),
    ("either_model", "RF or HGB (OR)", "#b84936", "^"),
    ("both_models", "RF and HGB (AND)", "#79377a", "v"),
    ("truth_v1", "Truth v1", "#555b63", "+"),
    ("reachu", "ReachU", "#8c4b26", "X"),
    ("rare_cluster", "Rare cluster", "#637d28", "<"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--original-run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--transparent", action="store_true",
                        help="Save with transparent figure, axes and legend backgrounds")
    args = parser.parse_args()
    with np.load(args.original_run / "prepared/data.npz") as ref, np.load(
        args.root / "model_run/out_of_fold_predictions.npz"
    ) as data:
        y = ref["truth"].astype(bool)
        assert np.array_equal(data["step"], ref["row_step"])
        assert np.isin(data["fold"], np.arange(1, 6)).all()
        fig, ax = plt.subplots(figsize=(8, 6.5))
        ax.plot([0, 1], [0, 1], ls="--", color="#a1aab2", lw=1)
        for method, title, color, marker in METHODS:
            pred = data[method]
            key = method + "_score"
            if key in data.files:
                scores = data[key]
                fpr, tpr, _ = roc_curve(y, scores)
                auc = roc_auc_score(y, scores)
                ax.plot(fpr, tpr, color=color, lw=1.6, label=f"{title} (AUC {auc:.3f})")
            else:
                ax.scatter([], [], color=color, marker=marker, label=title)
            fpr = (pred & ~y).sum() / (~y).sum()
            tpr = (pred & y).sum() / y.sum()
            ax.scatter(fpr, tpr, color=color, marker=marker, s=45, zorder=4)
        ax.set(title=f"All v3 reference labels ({len(y):,} records)",
               xlabel="False positive rate", ylabel="True positive rate",
               xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=.2)
        ax.legend(loc="lower right", fontsize=8, framealpha=0 if args.transparent else None)
        fig.suptitle("Truth v3 — 36-feature supervised comparison", fontsize=18, fontweight="bold")
        fig.text(
            .5, .015, "Curves sweep pooled held-out scores; markers show the original fold-specific decisions (or binary rules).\n"
            "Isolation Forest is a standalone baseline, not part of either ensemble.",
            ha="center", fontsize=10,
        )
        fig.tight_layout(rect=(0, .065, 1, .94))
        output = args.output or args.root / (
            "truth_v3_optimal_features_roc_transparent.png" if args.transparent
            else "truth_v3_optimal_features_roc.png"
        )
        fig.savefig(output, dpi=180, bbox_inches="tight", transparent=args.transparent)
        plt.close(fig)
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
