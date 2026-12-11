# ML2026_T18
T18.P9 - Improving trajectory data in mobile networks

For the configurable Python package, training and prediction commands, see [the pipeline guide](README_REFACTOR.md). The root entry point is `run.py`; defaults are in `configs/truth_v5.json`.

## Project completion assessments

- [Project completion assessment](PROJECT_COMPLETION_ASSESSMENT.md) ? Outcomes against the original project plan, including the Truth v5 results.
- [Truth v3 manual-label assessment](PROJECT_COMPLETION_ASSESSMENT_TRUTH_V3.md) ? The same objectives assessed against direct manual labels, with coverage and filtering trade-offs.

## Predict with the saved Truth v5 models

The models behind the Truth v5 comparison table are saved in the original ReachU project folder. From the repository folder, apply those fitted models and the Truth v1 and ReachU rules to a new trajectory CSV in PowerShell:

```powershell
python run.py predict-v5 `
  --input "C:\Run\ut\Machine Learning\ReachU\new_trajectory.csv" `
  --output "C:\Run\ut\Machine Learning\ReachU\new_trajectory_predictions"
```

Replace the example input and output paths. If the output folder exists, a timestamped sibling is created. The script creates labeled, retained, and suspicious CSV files for each method; `suspicious=True` means that method flagged the record for removal. It processes one trajectory at a time and does not apply the application-name filter.

The comparison table reports trajectory-held-out evaluation. The saved models used for prediction were subsequently refitted on all v5 training trajectories, so those scores are estimates rather than guarantees for new data. `predict-v5` uses `paths.v5_model_dir` in the config and requires the original prediction script and its model files to be present there. The `run.py predict` command described in the pipeline guide uses a separate `bundle.joblib` produced by the refactored training pipeline; it does not directly load these historical model files.
