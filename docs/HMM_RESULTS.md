# Truth v5: supervised HMM experiment

**Run date:** 2026-11-24. **Status:** experiment, not a production model or verified physical ground truth.

## Setup

The 23 newer v5 trajectories contain 535,572 records, of which 194,204 have `suspicious=True`. The first dataset is excluded; no application filter is applied. V5 includes pattern- and rule-derived reference decisions. The same 35 shared episode/cell features were used for all methods, and the reference labels were used to fit state transitions and Gaussian emissions; labels and pattern fields were not inputs. State transitions are between consecutive records within a trajectory in file order, with a fresh initial state at each trajectory. The HMM and features use later observations, so the workflow is offline.

The HMM uses two labeled states, Gaussian naive-Bayes emissions, median imputation, robust scaling, transition pseudocount 1.0 and Gaussian variance smoothing 0.0001. Five outer GroupKFold splits hold out whole trajectories. The posterior and emission-only thresholds are selected by F1 using two inner grouped folds on outer-training groups only. The Viterbi result is a sequence-level MAP decode and uses no threshold. Reported AUC and average precision use pooled held-out scores; differing score scales across folds may affect pooled ranking.

## Results against v5: held-out trajectories

| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention | ROC AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hmm_posterior | 64,690 | 31,569 | 129,514 | 309,799 | 67.20% | 33.31% | 44.54% | 82.03% | 0.8681 | 0.6865 |
| hmm_viterbi | 59,899 | 29,743 | 134,305 | 311,625 | 66.82% | 30.84% | 42.21% | 83.26% | undefined | undefined |
| gaussian_emission | 121,062 | 35,933 | 73,142 | 305,435 | 77.11% | 62.34% | 68.94% | 70.69% | 0.8704 | 0.6876 |

The HMM posterior decision has lower F1 and recall than the Gaussian-emission baseline on these held-out trajectories; Viterbi is also lower. The baseline controls for the emission model, but this is one architecture, smoothing and threshold grid, not a conclusion that every HMM will fail. Pooled ROC AUC is similar for the two score-bearing methods despite their different chosen decisions. Scores are not established to be calibrated.

The previous [v5 comparison](summaries/truth_v5_COMPARISON_SUMMARY.md) reported KNN F1 82.80%, recall 87.00%, precision 78.98% and retention 60.05%. All 23 v5 input-file SHA-256 hashes and the five outer test-group sets matched this run. These are different model designs and threshold grids, and model choices were informed by earlier work; this is not an untouched external test of the research process.

## Fold variation

| Fold | HMM threshold | Emission threshold | HMM recall | HMM F1 | Emission F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.025 | 0.400 | 78.77% | 78.41% | 74.33% |
| 2 | 0.010 | 0.010 | 23.55% | 33.08% | 73.90% |
| 3 | 0.010 | 0.010 | 23.22% | 34.93% | 80.43% |
| 4 | 0.900 | 0.010 | 21.22% | 31.10% | 78.34% |
| 5 | 0.900 | 0.900 | 14.49% | 22.69% | 21.50% |

Thresholds varied substantially across folds. On the full training data, the fitted record-to-record transition probabilities were 0.9752 for remaining not suspicious and 0.9563 for remaining suspicious. These are per-record probabilities in the observed message sequence, not probabilities per unit time. Repeated messages can increase apparent persistence; whether this explains the performance difference is a hypothesis, not established by this run.

## Original-timestamp coverage

Observed bins are counted per trajectory; empty input bins are excluded. Bad or delayed timestamps and unverified positions prevent claiming one correct observation in each interval.

- hmm_posterior: 132,852 observed bins; 25,867 have no retained record; 1,558 of those also have a nonpositive sequence gap indicator.
- hmm_viterbi: 132,852 observed bins; 23,708 have no retained record; 1,520 of those also have a nonpositive sequence gap indicator.
- gaussian_emission: 132,852 observed bins; 33,980 have no retained record; 1,736 of those also have a nonpositive sequence gap indicator.

## Outputs and verification

The configured output directory contains `results/agreement_metrics.csv` (aggregate and per-fold), `metrics_by_trajectory.csv`, `coverage_10_seconds.csv`, per-trajectory labeled/retained/suspicious outputs for each method and scope, `models/hmm.joblib`, `model_parameters.json`, `folds.json`, `config_used.json`, and source SHA-256 hashes. Use [HMM_EXPERIMENT.md](HMM_EXPERIMENT.md) for commands and details. The folder is approximately 1.81 GiB and should not be added wholesale to ordinary Git commits.

Independent checks compared source steps and labels, held-out group assignments, record partitions, selected thresholds, confusion matrices, ROC AUC, average precision and observed-bin coverage. The full-fit model was applied to a 19,053-record input without label fields and reproduced its saved full-fit output; this checks the prediction workflow, not generalization. All 11 repository tests passed.

For exact recomputation of ranking metrics from exported CSV scores with pandas, use `float_precision="round_trip"`: near-tied floating-point scores can otherwise be merged by the parser. Models fit on all v5 trajectories produce in-sample results on those trajectories.
