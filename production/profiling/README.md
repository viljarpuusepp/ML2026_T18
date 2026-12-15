# Refactor profiling and code-quality evidence

This directory preserves the audit snapshots used during the repository refactor. They show the code and file inventory at different points in time; they are **historical evidence**, not an assessment of the current working tree.

## Files

| Files | Purpose |
|---|---|
| [initial_audit.txt](initial_audit.txt), [audit2.txt](audit2.txt), [audit3.txt](audit3.txt), [audit6.txt](audit6.txt), [ruff_errors.txt](ruff_errors.txt) | Detailed lint output and example locations from different audit stages. |
| [ruff_audit_stats.txt](ruff_audit_stats.txt), [ruff_audit_stats2.txt](ruff_audit_stats2.txt), [ruff_audit_stats3.txt](ruff_audit_stats3.txt), [ruff_audit_stats6.txt](ruff_audit_stats6.txt) | Counts grouped by Ruff rule, useful for finding recurring formatting, typing, naming or documentation problems. |
| [duplicate_summary.txt](duplicate_summary.txt), [duplicate_summary2.txt](duplicate_summary2.txt), [duplicate_overlap_details.txt](duplicate_overlap_details.txt), [duplicate_overlap_details2.txt](duplicate_overlap_details2.txt) | Duplicated file-name, content/hash and overlap inventories used to identify redundant scripts/artifacts. Large or frequently repeated artifacts may have skipped overlap analysis. |
| [jscpd-report.md](jscpd-report.md), [jscpd-report.csv](jscpd-report.csv), [jscpd-report.html](jscpd-report.html) | Saved copy/paste detector report. This snapshot contains the initial Python-line duplication figure of 24.85% (2,079 of 8,367 lines). |
| [repo_full_structure.txt](repo_full_structure.txt), [repo_full_structure_change1.txt](repo_full_structure_change1.txt), [repo_full_structure_change2.txt](repo_full_structure_change2.txt), [repo_full_structure_change3.txt](repo_full_structure_change3.txt) | Repository structure inventories used to review directory moves and consolidation. |

## Interpretation

The [refactor overview](../../docs/refactor-overview.md#4-code-quality-evidence) summarizes the recorded sequence of scans: Python duplication fell from 24.85% to 8.81% to 3.17% in the historical scans, and the latest historical broad Ruff audit reported 2,276 findings. The file sets and rule scopes changed, so the numbers are not directly comparable as a controlled benchmark. The raw logs preserve those file paths and findings even if files were subsequently moved or deleted.

Lint results and duplicate-code reduction do not establish that outputs or accuracy are unchanged. For functional checks, consult the [replay validation](../../docs/replay-validation.md) and [comparison logs](../run_comparison_files/). To check the current code, run the repository tests and a new lint scan with a documented rule set; do not overwrite these snapshots.
