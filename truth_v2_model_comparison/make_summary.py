"""Write a short results report from the exported agreement and coverage tables."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent


def pct(value):
    return "undefined" if pd.isna(value) else f"{100 * value:.2f}%"


def main():
    metrics = pd.read_csv(ROOT / "results/agreement_metrics.csv")
    coverage = pd.read_csv(ROOT / "results/coverage_10_seconds.csv")
    lines = [
        "# Results: trajectory filter comparison",
        "",
        "These are agreements with the supplied v2 labels, not measured physical accuracy. "
        "The table uses five-fold trajectory-grouped out-of-fold predictions and only records "
        "with supplied labels. The positive class is suspicious.",
        "",
        "| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    selected = metrics[
        (metrics.scope == "out_of_fold") & (metrics.population == "manual_labels_only")
    ]
    for r in selected.itertuples():
        lines.append(
            f"| {r.method} | {r.TP:,} | {r.FP:,} | {r.FN:,} | {r.TN:,} | "
            f"{pct(r.precision)} | {pct(r.recall)} | {pct(r.f1)} | {pct(r.retention)} |"
        )
    lines += [
        "",
        "The same analysis including the assumed-negative days, per-fold results, "
        "and full-fit in-sample results appear in `results/agreement_metrics.csv`. "
        "Truth v1 has no radius multiplier in this experiment. "
        "A high recall can come with many reference-negative records removed. "
        "False positives and negatives describe disagreement with the reference, "
        "which may itself contain errors.",
        "",
        "## Original-timestamp coverage",
        "",
        "The next table sums observed 10-second intervals within each trajectory, "
        "using all reference and assumed-label records. Intervals with no observations "
        "in the input are not included. Timestamps may be delayed or incorrect; "
        "a retained record is not necessarily a valid physical measurement.",
        "",
        "| Method | Observed intervals | With retained records | Without retained records |",
        "| --- | ---: | ---: | ---: |",
    ]
    c = coverage[
        (coverage.scope == "out_of_fold") & (coverage.population == "all_labels")
    ]
    for method, group in c.groupby("method", sort=False):
        lines.append(
            f"| {method} | {group.observed_10s_intervals.sum():,} | "
            f"{group.intervals_with_retained_record.sum():,} | "
            f"{group.intervals_without_retained_record.sum():,} |"
        )
    lines += [
        "",
        "The coverage CSV also separates manually labeled records and counts "
        "intervals containing a nonpositive sequence time gap. A nonpositive gap is "
        "a timing warning, not proof of a wrong timestamp. See `README.md` and "
        "`FEATURES.md` for methods, caveats, scripts, files, and the Trace workflow.",
        "",
    ]
    (ROOT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
