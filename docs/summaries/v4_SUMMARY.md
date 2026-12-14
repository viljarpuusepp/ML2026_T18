# Unsupervised results for teammate label sets

Both label sets contain the same 535,572 records from 23 trajectories; they were not used to fit or choose either model. The input includes all applications, including 86,527 records absent from filtered v3, and does not include the first dataset.

## Held-out model decisions

| Method | Flagged | Retained | Retained % |
|---|---:|---:|---:|
| rare_cluster | 189,606 | 345,966 | 64.60% |
| isolation_forest | 210,476 | 325,096 | 60.70% |

## Agreement with teammate labels

For this table only, `label = 1` is treated as the positive class. Its meaning is not confirmed; pattern labels may describe a pattern rather than an incorrect location. These are agreements with the two separate reference flags, not verified accuracy.

| Model | Reference | Both 1 | Model 1 / reference 0 | Model 0 / reference 1 | Precision if 1 is positive | Recall if 1 is positive | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| rare_cluster | pattern_label_1 | 24,870 | 164,736 | 164,732 | 13.12% | 13.12% | 13.12% |
| rare_cluster | transition_label_1 | 24,293 | 165,313 | 42,929 | 12.81% | 36.14% | 18.92% |
| isolation_forest | pattern_label_1 | 10,795 | 199,681 | 178,807 | 5.13% | 5.69% | 5.40% |
| isolation_forest | transition_label_1 | 23,758 | 186,718 | 43,464 | 11.29% | 35.34% | 17.11% |

## Agreement with v3 direct-manual records

Only 362,608 matching direct-manual v3 records are included here. Other v3 labels include inferred or rule-generated decisions. These labels are not independently verified physical positions.

| Model | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| rare_cluster | 5,382 | 110,295 | 1,774 | 245,157 | 4.65% | 75.21% | 8.76% |
| isolation_forest | 3,455 | 127,455 | 3,701 | 227,997 | 2.64% | 48.28% | 5.00% |

## Coverage and caveats

Observed 10-second intervals are counted separately by trajectory from original timestamps. Empty input intervals are excluded. Timestamp errors and lack of verified location mean the result does not guarantee a correct point.
- rare_cluster: 132,852 observed intervals; 49,478 have no retained records.
- isolation_forest: 132,852 observed intervals; 54,447 have no retained records.

Rare-cluster rarity is defined by training **episode** share, and Isolation Forest threshold is a training-episode score quantile. The resulting removed record share can be much larger than 5%, particularly when episodes have many records or held-out trajectories differ. Both use offline features from surrounding episodes. Folds isolate trajectories and preprocessors are fitted only on training trajectories. Full-fit outputs on these same records are in-sample.

Unlike the previous filtered-v3 experiment, this run includes all applications and omits the first dataset; the different input population and trajectory folds prevent a direct attribution of changes in metrics to the new labels. The model choices were informed by prior experiments and are not a completely untouched external test.
