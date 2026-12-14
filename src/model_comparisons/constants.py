EXPERIMENT_DIRS = {
    "v2": "truth_v2_model_comparison_v3_with_first",
    "v3": "truth_v3_model_comparison",
    "v4": "teammate_v4_unsupervised",
    "v5": "truth_v5_model_comparison",
}

UNSUPERVISED_METHODS = ("rare_cluster", "isolation_forest")
BASE_METHODS = (*UNSUPERVISED_METHODS, "knn", "truth_v1", "reachu")
TREE_METHODS = ("random_forest", "hist_gradient_boosting")
V5_METHODS = (
    *UNSUPERVISED_METHODS,
    "knn",
    *TREE_METHODS,
    "either_model",
    "both_models",
    "truth_v1",
    "reachu",
)
