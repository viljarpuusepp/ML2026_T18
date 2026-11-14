# Results: trajectory filter comparison

These are agreements with the supplied v2 labels, not measured physical accuracy. The table uses five-fold trajectory-grouped out-of-fold predictions and only records with supplied labels. The positive class is suspicious.

| Method | TP | FP | FN | TN | Precision | Recall | F1 | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rare_cluster | 10,264 | 107,334 | 3,384 | 591,477 | 8.73% | 75.21% | 15.64% | 83.49% |
| isolation_forest | 7,232 | 285,861 | 6,416 | 412,950 | 2.47% | 52.99% | 4.72% | 58.86% |
| knn | 2,256 | 20,705 | 11,392 | 678,106 | 9.83% | 16.53% | 12.32% | 96.78% |
| truth_v1 | 5,928 | 19,759 | 7,720 | 679,052 | 23.08% | 43.43% | 30.14% | 96.39% |
| reachu | 6,075 | 211,088 | 7,573 | 487,723 | 2.80% | 44.51% | 5.26% | 69.52% |

The same analysis including the assumed-negative days, per-fold results, and full-fit in-sample results appear in `results/agreement_metrics.csv`. Truth v1 has no radius multiplier in this experiment. A high recall can come with many reference-negative records removed. False positives and negatives describe disagreement with the reference, which may itself contain errors.

## Original-timestamp coverage

The next table sums observed 10-second intervals within each trajectory, using all reference and assumed-label records. Intervals with no observations in the input are not included. Timestamps may be delayed or incorrect; a retained record is not necessarily a valid physical measurement.

| Method | Observed intervals | With retained records | Without retained records |
| --- | ---: | ---: | ---: |
| rare_cluster | 130,800 | 107,635 | 23,165 |
| isolation_forest | 130,800 | 72,291 | 58,509 |
| knn | 130,800 | 128,144 | 2,656 |
| truth_v1 | 130,800 | 127,136 | 3,664 |
| reachu | 130,800 | 119,945 | 10,855 |

The coverage CSV also separates manually labeled records and counts intervals containing a nonpositive sequence time gap. A nonpositive gap is a timing warning, not proof of a wrong timestamp. See `README.md` and `FEATURES.md` for methods, caveats, scripts, files, and the Trace workflow.
