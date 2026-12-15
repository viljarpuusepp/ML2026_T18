# Experiment reruns

Use this directory for fresh runs and reproduced outputs, rather than writing to the historical [originals](../originals/) archive.

Generated files can be large. The team uses local or shared OneDrive storage for large rerun artifacts; the repository intentionally tracks this guide rather than the generated datasets, predictions or model bundles. Access to shared files is not assumed. If a shared run is required, obtain its actual location from the team and pass it explicitly.

## Example commands

Install the package from the repository root first:

```sh
python -m pip install -e .
python -m model_comparisons.run_comparison --version v5 --root artifacts/reruns/v5_comparison
```

The V3–V5 comparison runner normally restores archived dataset and feature inputs. Start each independent run in a fresh directory; alternatively pass an absolute output directory on another drive. To resume supported stages, follow the [replay launcher guide](../../production/rerun_scripts/README.md).

The configurable `run.py` workflows use paths from their own JSON configurations, which may point outside the repository. The original Truth V1 reference uses radius multiplier 2; the current default uses 1 and is a distinct labeling run.

## Expected output

Depending on the workflow, a run directory contains assembled data, prepared feature arrays, fitted models, out-of-fold predictions, full-fit predictions, row-level exports, coverage and agreement metrics. Preserve the exact input provenance, config and software versions when sharing a result. Do not use in-sample full-fit decisions to report held-out accuracy.

See the [reproduction guide](../../docs/reproduce.md), [replay validation](../../docs/replay-validation.md), and the [model guide](../../docs/models/MODEL_GUIDE.md). The original-script and refactored output comparison logs are in [production/run_comparison_files](../../production/run_comparison_files/).
