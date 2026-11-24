# Supervised HMM on Truth v5

This experiment uses v5 record labels as the two states: `False` means retained / not suspicious and `True` means suspicious. It fits initial state and transition probabilities from labeled training trajectories using additive pseudocounts, and fits a Gaussian naive-Bayes emission model to the shared episode and cell-context features. Labels are reference decisions, not verified physical movement. This is supervised parameter estimation, not unsupervised discovery of physically true states.

Observations are processed in input file order and each trajectory starts a new chain. It uses no transition across trajectories. It does not assume the timestamp is a reliable arrival clock or infer exact flight or road movement. Features and forward-backward smoothing use later observations, so the method is offline. Rows in a single episode share emission features; transitions and states operate per record. Record-level labeled states represent the v5 record decisions; an edge drawn by reconnecting retained records may not be an original jump.

## Comparison

- `hmm_posterior`: thresholded forward-backward state posterior; threshold selected by F1 in grouped inner folds of outer training trajectories.
- `hmm_viterbi`: most likely whole state sequence under the HMM; it is not a thresholded posterior and has no separate ranking metric.
- `gaussian_emission`: the same supervised Gaussian emission model without HMM transitions; threshold chosen in the same training-only grouped inner-fold procedure. Comparing this baseline with the HMM helps assess the effect of sequence modeling.

Probabilities are model scores, not verified calibrated probabilities. Gaussian independence, repeated observations and correlated features can lead to overconfidence. Reporting ROC AUC and average precision from scores does not require or imply calibration. Out-of-fold ranking metrics pool scores from different fitted models. Full-fit results on the training trajectories are in-sample. Prior experimentation can affect feature selection; this is not an untouched external test of the entire research process.

The default config uses 23 newer v5 trajectories, excludes the first dataset, and does not apply the application allowlist, matching the population of the earlier v5 comparison. Initial probabilities, transition smoothing, variance smoothing, thresholds and validation counts are configurable in `configs/truth_v5_hmm.json`. The v5 population contains rule- and pattern-derived labels that may resemble features and inferred states.

## Commands

Run from the repository root:

```powershell
python run.py hmm-train --config configs/truth_v5_hmm.json
python run.py hmm-predict --config configs/truth_v5_hmm.json --input "C:/path/trajectory.csv" --output "C:/path/predictions"
```

Default training outputs remain in the external ReachU project folder. Existing output names receive a timestamped sibling; set `paths.output_dir` to the intended training run before predicting. Input trajectories must contain the raw columns needed by the shared feature builder; prediction does not need labels. Model bundles contain serialized Python objects and must come from a trusted source.

Each training run saves a model bundle, config, source hashes, fold details, transition counts/probabilities, held-out and full-fit labeled/retained/suspicious CSVs, confusion/ranking metrics by fold and trajectory, and 10-second interval coverage. Full-fit predictions on training data are in-sample. Coverage uses original timestamps and observed bins only; it does not guarantee a correct point per interval. The two score-bearing methods export `model_score`; higher means more suspicious. False positives and false negatives are disagreements with v5, not evidence of physically correct or incorrect locations.

## Experiment results

See [HMM_RESULTS.md](HMM_RESULTS.md) for the dated held-out comparison and its limitations.
