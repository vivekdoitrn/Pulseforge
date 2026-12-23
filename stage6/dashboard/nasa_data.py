"""NASA Milling result registry. Only SAVED results of the separate NASA experiment (stage6/results/phase3/nasa and its score cache). Never mill.mat / mill.zip."""
R, K = "stage6/results/phase3/nasa/", "stage6/cache/phase3/nasa/"
HN = "python -m stage6.phase3.nasa.data / experiments / analysis / analysis corrections (needs stage6/data/nasa_milling/mill.zip)"
REG = {
    "main": (R + "nasa_main_results.csv", ("threshold_mm", "model", "runs", "cases", "worn_runs", "prevalence", "pr_auc", "pr_auc_ci_lo", "pr_auc_ci_hi", "roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi", "precision", "recall", "f1"), HN),
    "chance": (R + "nasa_chance_level_comparison.csv", ("threshold_mm", "model", "chance_pr_auc_worn_share", "pr_auc_minus_chance", "lo", "hi", "roc_auc_minus_0.5", "roc_lo", "roc_hi"), HN),
    "paired": (R + "nasa_paired_differences.csv", ("threshold_mm", "model_a", "model_b", "pr_auc_diff", "pr_lo", "pr_hi"), HN),
    "per_case": (R + "nasa_per_case_roc.csv", ("threshold_mm", "model", "case", "material", "roc_auc"), HN),
    "pooling": (R + "nasa_pooling_check.csv", ("threshold_mm", "model", "per_case_median", "per_case_mean", "pooled_roc_auc"), HN),
    "validation": (R + "nasa_data_validation.csv", ("check", "documented", "found", "ok"), HN),
    "cases": (R + "nasa_case_summary.csv", ("case", "material", "runs", "runs_with_VB", "max_VB", "healthy_runs", "worn_runs_0.2", "worn_runs_0.3", "worn_runs_0.4"), HN),
    "prev_diag": (R + "nasa_prevalence_baseline_diagnostic.csv", ("item", "value"), HN),
    "scores": (K + "nasa_run_scores.csv", ("threshold_mm", "model", "case", "run_index", "material", "VB", "worn", "score", "decision_threshold"), HN),
}
MODELS = ("if", "eif", "rrcf", "rf")
BASELINES = ("run_order", "operating_conditions")
LABEL = {"if": "IF", "eif": "EIF", "rrcf": "RRCF", "rf": "RF", "run_order": "Run order", "operating_conditions": "Op. conditions", "prevalence": "Train-prevalence (artifact)"}
MATERIAL = {1: "Cast iron", 2: "Steel"}
THRESHOLDS = (0.2, 0.3, 0.4)
