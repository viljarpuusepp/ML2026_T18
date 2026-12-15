# Saved replay-comparison reports

These text files contain the file-level and content-level differences between the original experiment archive, a rerun of its original scripts, and a rerun of the refactored modules. They document the integration checks undertaken during the repository refactor.

## How to read the reports

Each comparison folder normally contains three files:

- `archive_vs_old_rerun.txt`: changes already present when the original implementation is rerun.
- `archive_vs_refactored.txt`: differences between the saved historical archive and the refactored rerun.
- `old_rerun_vs_refactored.txt`: the most relevant pairing for isolating the effect of refactoring under the exercised conditions.

Reports distinguish identical/different bytes, files present on only one side, and content checks for supported CSV/NPZ files. A byte difference is not necessarily a changed prediction: row ordering, floating-point precision, ZIP metadata, runtime and Markdown/JSON serialization can differ. "Unchecked" does not imply matching contents or equivalent reloaded-model behavior.

| Directory | Experiment identified by report headers |
|---|---|
| [v2v3comp_combined_diffs/](v2v3comp_combined_diffs/) | Truth V2–V3 comparison including the first dataset. |
| [v3_combined_diffs/](v3_combined_diffs/) | Truth V3 comparison. |
| [v4_combined_diffs/](v4_combined_diffs/) | Teammate V4 unsupervised comparison. |
| [v5_combined_diffs/](v5_combined_diffs/) | **Verification needed:** all three committed files currently have V2–V3 headers and are byte-identical to the corresponding V2–V3 files. They must not be treated as independent V5 comparison evidence. |

The copied V5 report files are preserved as found. The [replay validation](../../docs/replay-validation.md) documents the original author's V5 validation claim and the limitations of the subsequent follow-up; obtain the actual V5 reports from the original comparison artifacts or regenerate them before citing those detailed comparisons independently.

Historical paths printed inside these files reflect the old directory layout, not necessarily current repository paths. The archives now live under [artifacts/originals](../../artifacts/originals/). Large new runs are kept separately.

## Reproducing the checks

Use [the replay launcher guide](../rerun_scripts/README.md) for the original and refactored runs and the [comparison utility](../rerun_scripts/compare_run_contents.py) to create new reports. The [refactor overview](../../docs/refactor-overview.md) and [replay-validation document](../../docs/replay-validation.md) summarize the integration evidence and its scope. Preserve the historical reports, and write new comparisons into a fresh directory.
