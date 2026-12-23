"""AI4I 2020 result registry: every file the AI4I pages may read. Only SAVED results (development cross-validation outputs of Stage 6 and aggregate historical Stage 5 tables).
Never the dataset, never row-level locked-set outputs (outputs/consolidated_results.csv), never the original pipeline."""
P1, P2, P3, S5 = "stage6/results/phase1/", "stage6/results/phase2/", "stage6/results/phase3/twf_ai4i/", "stage5/results/"
H1, H2, H3 = "python -m stage6.make_figures_phase1 (results from stage6.nested_scores / ensemble / thresholds)", "python -m stage6.robustness / stage6.xai_rf / stage6.xai_detectors", "python -m stage6.phase3.twf_ai4i.audit / wear_ceiling / model_behaviour"
HS5 = "historical Stage 5 table (restore from the backup; it cannot be regenerated without reading the locked set)"
REG = {
    "rules": (P1 + "thresholds_rules.csv", ("model", "rule", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "alerts_per_1000", "precision_ci", "recall_ci", "f1_ci"), H1),
    "pr_curves": (P1 + "thresholds_pr_curves.csv", ("model", "precision", "recall"), H1),
    "ens_summary": (P1 + "ensemble_summary.csv", ("method", "group", "pr_auc_pooled", "roc_auc_pooled", "pr_auc_fold_mean", "pr_auc_fold_sd"), H1),
    "per_type": (P1 + "ensemble_per_type.csv", ("method", "type", "n", "detected", "recall"), H1),
    "type_comp": (P1 + "type_composition.csv", (), H1),
    "robust_family": (P2 + "robustness_family_common.csv", ("model", "family", "scenarios", "mean_pr_auc_retained", "worst_pr_auc_retained"), H2),
    "robust_scen": (P2 + "robustness_common_scenarios.csv", ("model", "family", "scenario", "clean_pr_auc", "pr_auc", "pr_auc_retained"), H2),
    "robust_rank": (P2 + "robustness_ranking.csv", ("model", "clean_pr_auc", "mean_pr_auc_retained", "worst_pr_auc_retained", "worst_scenario"), H2),
    "rrcf_repeat": (P2 + "rrcf_scoring_repeatability.csv", ("fold", "spearman"), H2),
    "shift_cov": (P2 + "shift_covariate.csv", ("model", "shift", "pr_auc", "d_pr_auc", "prevalence_shifted", "prevalence_unshifted"), H2),
    "shift_wear": (P2 + "shift_train_wear.csv", ("model", "pr_auc_full_train", "pr_auc_low_wear_train", "d_pr_auc"), H2),
    "xai_rf": (P2 + "xai_rf_importance.csv", ("feature", "mean_abs_shap_all_rows", "mean_abs_shap_failures"), H2),
    "xai_rf_rule": (P2 + "xai_rf_rule_agreement.csv", ("failure_type", "n", "top1_is_defining_input", "chance_level"), H2),
    "xai_det": (P2 + "xai_detectors_sensitivity_summary.csv", ("model", "group", "n"), H2),
    "xai_det_rule": (P2 + "xai_detectors_rule_agreement.csv", ("model", "failure_type", "n", "top1_group_is_defining", "chance_level"), H2),
    "xai_cases": (P2 + "xai_cases.csv", ("failure_type", "case", "rf_probability", "rf_threshold", "rf_flag"), H2),
    "twf_counts": (P3 + "twf_counts.csv", ("quantity", "value"), H3),
    "twf_hazard": (P3 + "twf_hazard_by_wear.csv", ("wbin", "rows", "twf", "twf_rate", "rate_ci_lo", "rate_ci_hi"), H3),
    "twf_models": (P3 + "twf_model_behaviour.csv", ("model", "twf_pr_auc", "twf_pr_auc_ci_lo", "twf_pr_auc_ci_hi"), H3),
    "twf_band": (P3 + "twf_recall_by_wear_band.csv", ("wear_band", "model", "twf_rows", "twf_flagged", "healthy_rows", "healthy_flagged", "healthy_alarm_rate"), H3),
    "twf_bench": (P3 + "twf_wear_benchmark.csv", ("benchmark", "pr_auc", "pr_auc_ci_lo", "pr_auc_ci_hi"), H3),
    "s5_main": (S5 + "final5_main.csv", ("config", "model", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn"), HS5),
    "s5_ci": (S5 + "final5_ci.csv", ("config", "model", "metric", "ci_low", "ci_high"), HS5),
}
MODELS = ("if", "eif", "rrcf", "rf")
SENSORS = ("AirTemp", "ProcessTemp", "RotSpeed", "Torque", "ToolWear")
FAILURE_TYPES = ("TWF", "HDF", "PWF", "OSF", "RNF")
TYPE_NAME = {"TWF": "Tool wear (TWF)", "HDF": "Heat dissipation (HDF)", "PWF": "Power (PWF)", "OSF": "Overstrain (OSF)", "RNF": "Random (RNF)"}
