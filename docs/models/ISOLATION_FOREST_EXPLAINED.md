# How Isolation Forest works in the ReachU experiment

## Purpose

Isolation Forest assigns an anomaly score to each observation based on how easily it can be separated from the rest of the data. In this project, each observation given to the model is a **location episode**, not an individual network message. A higher score identifies an episode that looks unusual according to the features supplied to the model. It does not prove that the location is wrong.

The model is unsupervised: it was fitted without the `suspicious` reference labels. We used those labels afterward to compare its flags with the project's agreed rule-generated reference.

## How the algorithm works

1. **Build many random trees.** For each tree, the algorithm samples observations and repeatedly chooses a feature and a random split value for that feature. This divides observations into smaller groups.
2. **Isolate observations.** The divisions continue until an observation is isolated or another stopping condition is reached. The number of divisions needed is its path length in that tree.
3. **Combine the trees.** Unusual combinations of features tend to be separated with fewer divisions. The forest combines the isolation information from all trees to calculate an anomaly score.
4. **Choose a cutoff.** A score alone does not say which observations to remove. A threshold converts scores into flags; changing it changes the tradeoff between finding more potential anomalies and removing more potentially valid records.

For illustration, imagine most episodes have nearby neighbors and moderate time gaps, while one episode has unusually large separations on both sides. Random splits may separate that episode quickly. Real episodes have several interacting features, so a large distance by itself does not guarantee a high score.

## How we prepared the ReachU data

The source is `data_mod.csv`, with 15,875 records. Consecutive records form one episode when they have the same cell identifier, latitude, longitude, and network generation. This produced **2,564 episodes**. Records in the same episode receive the same score and flag; the number of messages within an episode is itself one input feature.

For each episode, we calculated features from the preceding and following episodes:

- Minimum separations between their circular location areas, as well as the separation between the previous and next areas.
- Time gaps and minimum implied speeds on each side; nonpositive time gaps receive separate indicators.
- The episode's effective outer radius, number of records, and duration.

Numeric magnitudes are transformed using `log1p`, which means `log(1 + value)` and reduces the dominance of very large values. Missing feature values are filled using medians calculated on training episodes; missingness indicators are added where the fitted imputer identifies missing values.

For the circular approximations, the experiment uses twice the supplied outer radius for `4G` and the original radius for other networks. The 2× factor is an assumption, not a calibrated measurement. A minimum separation is the center-to-center distance minus the two effective radii, with negative results set to zero. This is a lower bound under the circular approximation, not a GPS measurement.

## Training, scoring, and filtering

The script takes the first 70% of records in file order for training and moves the split forward to an episode boundary. The training portion contains **11,134 records and 1,631 episodes**. The holdout begins at step **11135** and contains **4,741 records**. No reference labels are used to fit the model or select its threshold.

The experiment uses 200 trees with random seed 42. It sets the cutoff at the **95th percentile of anomaly scores on training episodes**: approximately `0.6283` in this run. Episodes scoring at or above that cutoff are flagged. This flagged 82 of 1,631 training episodes, approximately 5%. Because episodes contain different numbers of records, it does **not** imply that 5% of records, or 5% of real locations, are anomalous.

The script calculates the anomaly score as the negative of scikit-learn's `score_samples` result, so **larger values mean more unusual** in the output. The value is not a calibrated probability that the episode is wrong. The cutoff is an exploratory choice and is not independently validated.

The [Isolation Forest retained file](<../../../../artifacts/originals/Unsupervised models/isolation_forest/isolation_forest_retained.csv>) contains the records whose episodes were not flagged. It includes 13,548 retained records from both portions; 2,327 records were flagged. For map lines, use `prev_isolation_retained_latitude` and `prev_isolation_retained_longitude`. They point to the previous retained record, but a line can bridge removed records.

## Comparison with the reference

On the 4,741 holdout records, the model was compared with the agreed reference labels:

| Reference label | Flagged suspicious | Retained |
|---|---:|---:|
| Suspicious | 197 | 38 |
| Not suspicious | 146 | 4,360 |

This is **96.1% agreement** with the reference. The model flags **83.8%** of reference-suspicious holdout records, and **57.4%** of its flagged holdout records are reference-suspicious. These are record-weighted results: episodes with many messages count many times in the matrix, even though the model was trained at episode level.

The reference labels are themselves rule-generated, not independently verified physical locations. The model's features overlap with the ideas used by those rules, so agreement is not proof that the model identifies actual errors. The model also flags steps 1814 and 1870, which the reference retains.

Of 1,227 holdout 10-second timestamp bins containing input records, **127 have no record retained** by this model. This is not a guarantee of correct coverage: timestamps can be wrong, retained records can be wrong, and intervals with no input records are excluded.

## Important constraints

- Features use both preceding and following episodes. This is an **offline** method; it cannot produce the same features immediately as a record arrives. Features are calculated before the split, so information around the boundary may cross it.
- Event timestamps may be delayed or wrong. A time gap or implied speed can therefore make an otherwise valid episode appear unusual.
- Unusual does not necessarily mean incorrect. A valid isolated journey segment may be flagged; a repeated or systematic error may look normal.
- Locations and network events from the same journey can appear in both portions. A separate journey with independently reviewed observations would provide a stronger test.
- The 95th-percentile threshold and model settings were chosen for this experiment. The holdout has already been used for comparison and should not be treated as an untouched final test after further tuning.

## Files and reproduction

- `trajectory_unsupervised_experiment.py`, in the parent ReachU folder, creates the features, trains the model, calculates scores, and writes the experiment outputs. Running it overwrites the experiment's generated CSV and JSON files.
- `episode_scores.csv` contains one row per episode and the Isolation Forest score and flag.
- `episode_model_labeled.csv` contains all source records with episode features, model results, partition, and reference label.
- `isolation_forest_retained.csv` contains only records not flagged by Isolation Forest.
- `summary.json` records the threshold, feature names, split, and comparison counts.

The generation script requires Python, pandas, NumPy, and scikit-learn. It verifies the ground-truth reference checksum before evaluating and does not modify that reference.
