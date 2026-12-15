
# Team contributions — ML2026_T18

## Viljar Puusepp

- Trajectory data investigation, Truth v1 labeling rules, manual Truth v2/v3 annotation, new-data label mapping and Truth v5 label union.
- Episode-based anomaly features; rare-cluster and Isolation Forest experiments; supervised KNN, Random Forest and Histogram Gradient Boosting comparisons, ensembles, robustness and HMM experiments.
- Model evaluation: grouped validation, metrics and ROC/AUC, retained-record and time-coverage analysis, computation-time benchmarks and assessment against the ReachU rule.
- Designed and developed the separate Trace inspection tool used for visual review, annotation and comparison.
- Refactored my code to the configurable training/prediction pipelines and maintained reproducibility documentation.
- Project document contributor; 49 Git-authored commits at reviewed revision `159856d` (two author identities; count does not measure contribution size).

[Detailed contribution and evidence](viljar.md)

## Marielin

- Domain analysis and exploratory data analysis
- Project document contributor
- Organized team meetings and helped lead project discussions
- Intermediate and final project presentation

- Created the V4 labels and labeling scripts
- Reorganized the repository and refactored shared pipeline code, including configuration and path handling
- Audited code quality and fixed PEP 8 issues
- Reran the V2-V5 workflows and compared archived, original-script, and refactored outputs

- Introduced the initial logic for the configurable training/prediction pipelines, integrated the subsequent refactor, and maintained reproducibility and project documentation.

## Ibrahim

- Feature engineering and rule-based baseline
- Attribute filter and context-feature filters exported to SQL (models/first_dataset_filters)
- Feature test on the 23 devices and the circle-overlap rule (models/feature_engineering_v3)
- Filters that keep the 15-minute windows, including an SQL filter for unsorted records, and feature importance (models/feature_engineering_v3)

## Umid

- v3 evaluation logic
