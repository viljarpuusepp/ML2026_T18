"""Create the v3 comparison report from held-out metrics and coverage."""

from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / Path(__file__).resolve().parent.name


def pct(x):
    return "undefined" if pd.isna(x) else f"{x * 100:.2f}%"


def main():
    m = pd.read_csv(ROOT / "results/metrics_by_label_origin.csv")
    c = pd.read_csv(ROOT / "results/coverage_10_seconds.csv")
    info = json.loads(
        (ROOT / "dataset/dataset_summary.json").read_text(encoding="utf8")
    )
    lines = [
        "# Filtered v3 and first-dataset comparison",
        "",
        f"The {info['rows']:,} input records come from {info['trajectories']} grouped trajectories. Reference labels combine {info['manual_rows']:,} direct v2 manual transfers, {info['duplicate_rows']:,} inferred duplicate resolutions and {info['rule_rows']:,} Truth v1 rule decisions. The rule-derived reference labels are not independent ground truth.",
        "",
        f"The first dataset contributes {info['first_filtered_rows']:,} records after the exact allowlist; {info['first_excluded_rows']:,} NSMF records, including {info['first_excluded_suspicious']:,} labeled suspicious, were excluded. Its indoor and cell-type fields are missing.",
        "",
        "## Trajectory-held-out results: direct manual labels",
        "",
        "Each trajectory appears in one outer test fold only. Confusion counts and metrics below include only records carrying direct v2 manual labels; positive means suspicious. Models may have trained on rule-generated labels from other trajectories.",
        "",
        "| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    selected = m[(m.scope == "out_of_fold") & (m.label_origin == "direct_manual")]
    for r in selected.itertuples():
        lines.append(
            f"| {r.method} | {r.TP:,} | {r.FP:,} | {r.FN:,} | {r.TN:,} | {pct(r.precision)} | {pct(r.recall)} | {pct(r.f1)} | {pct(r.retention)} |"
        )
    lines += [
        "",
        "See `results/metrics_by_label_origin.csv` for the three reference origins and all labels, and `results/metrics_by_trajectory_and_origin.csv` for individual trajectories. The Truth v1 method generated the v1-rule portion of the reference labels, so evaluating it against those same labels is circular. Full-fit metrics are in-sample and should not be compared as held-out performance.",
        "",
        "## Original-timestamp coverage",
        "",
        "Counts sum 10-second intervals observed within each trajectory. Empty input intervals are excluded; retained observations are not proven physically valid and timestamps can be unreliable.",
        "",
        "| Method | Observed intervals | At least one retained record | No retained records |",
        "| --- | ---: | ---: | ---: |",
    ]
    cs = c[(c.scope == "out_of_fold") & (c.population == "all_labels")]
    for name, g in cs.groupby("method", sort=False):
        lines.append(
            f"| {name} | {g.observed_10s_intervals.sum():,} | {g.intervals_with_retained_record.sum():,} | {g.intervals_without_retained_record.sum():,} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "This is a comparison of decisions, not verified physical accuracy. The new `indoor` and `celltype_name` fields are preserved but not model inputs in this rerun; evaluating them requires a separate experiment. No radius multiplier is applied. See `README.md` for the workflow and limitations.",
        "",
    ]
    trajectory_metrics = pd.read_csv(
        ROOT / "results/metrics_by_trajectory_and_origin.csv"
    )
    first = trajectory_metrics[
        (trajectory_metrics.scope == "out_of_fold")
        & (trajectory_metrics.trajectory_id == "Data_track1")
        & (trajectory_metrics.label_origin == "direct_manual")
    ]
    first.to_csv(ROOT / "results/first_dataset_metrics.csv", index=False)
    lines += [
        "## First dataset: trajectory-held-out results",
        "",
        "These results cover the first dataset after the exact application filter. It has only 20 directly labeled suspicious records, so recall is sensitive to individual records.",
        "",
        "| Method | TP | FP | FN | Precision | Recall | F1 | Retained |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in first.itertuples():
        lines.append(
            f"| {r.method} | {r.TP:,} | {r.FP:,} | {r.FN:,} | {pct(r.precision)} | {pct(r.recall)} | {pct(r.f1)} | {r.TN + r.FN:,} |"
        )
    lines.append("")
    runtime_file = ROOT / "results/runtime_by_trajectory.csv"
    if runtime_file.exists():
        timing = pd.read_csv(runtime_file)
        environment = json.loads(
            (ROOT / "results/runtime_environment.json").read_text(encoding="utf8")
        )
        overall = m[(m.scope == "out_of_fold") & (m.label_origin == "all")].set_index(
            "method"
        )
        lines += [
            "## Runtime and retained data",
            "",
            "One sequential wall-clock run on this computer, using the full-fit models. Time includes reading each source CSV and required feature creation; model-loading time is separate. Truth v1 includes a temporary CSV write and reread. These are approximate implementation-specific timings, not a comparison of training costs. Retained counts are from held-out OOF decisions.",
            "",
            "| Method | OOF records retained | Inference time, seconds | Model loading, seconds |",
            "| --- | ---: | ---: | ---: |",
        ]
        for method in ["reachu", "truth_v1", "rare_cluster", "isolation_forest", "knn"]:
            t = timing[timing.method.eq(method)].total_inference_s.sum()
            q = overall.loc[method]
            retained = int(q.TN + q.FN)
            load = environment["model_load_seconds"].get(method)
            load_text = f"{load:.2f}" if load is not None else "not applicable"
            lines.append(f"| {method} | {retained:,} | {t:.2f} | {load_text} |")
        lines.append("")
    (ROOT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
