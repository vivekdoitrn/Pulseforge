"""Stage 5 configurations, FROZEN before the locked evaluation. Every choice below was made from DEV-fold results
(stage5/results/screen_*.jsonl) using the selection rule: highest mean DEV PR-AUC; if within 0.01 prefer a set without absolute
temperatures (a row-position proxy), then fewer features. No locked-set number was used (it is read only by final5_scores.py)."""
FINAL5 = {
    "if":    {"fs": "F8_derived_only", "params": None, "why": "Stage 4 tuned params kept (scaler/param re-tune gains were within selection noise)"},
    "eif":   {"fs": "F7_core3_noabs", "params": {"ntrees": 300, "sample_size": 4096, "ndim": 2, "ntry": 1, "coefs": "uniform", "prob_pick_avg_gain": 0.5,
                                                   "prob_pick_pooled_gain": 0, "scoring_metric": "depth", "random_seed": 42}, "why": "best of 8 random DEV configs + Stage 4 params"},
    "rrcf":  {"fs": "F8_derived_only", "params": None, "why": "Stage 4 tuned params kept; F8 vs F0 compared on DEV folds 0-4"},
    "rf":    {"fs": "F8_derived_only", "params": None, "why": "Stage 4 tuned params kept (re-tune gain <= 0.002)"},
    "lof":   {"fs": "F8_derived_only", "params": {"n_neighbors": 50, "scaler": "quantile", "metric": "euclidean"}, "why": "best DEV grid cell (233 configs)"},
    "ocsvm": {"fs": "F8_derived_only", "params": {"nu": 0.005, "gamma": 0.01, "kernel": "rbf", "scaler": "standard"}, "why": "best DEV grid cell (400 configs; nu at grid edge)"},
}
