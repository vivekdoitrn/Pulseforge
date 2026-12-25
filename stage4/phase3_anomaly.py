"""Phase 3 - Isolation Forest and Extended Isolation Forest (isotree). Screening on 5 folds, confirmation on 15."""
import json, random, sys
from stage4.search import evaluate_config

F5, F15 = list(range(5)), list(range(15))

IF_GRID = {"n_estimators": [100, 200, 500], "max_samples": [64, 128, 256, 512, 1024, "auto"],
           "max_features": [0.4, 0.6, 0.8, 1.0], "bootstrap": [False, True]}
IF_BASE = {"n_estimators": 200, "max_samples": 256, "contamination": "auto", "random_state": 42}

EIF_GRID = {"ntrees": [100, 200, 500], "sample_size": [64, 128, 256, 512, 1024], "ndim": [1, 2, 3, 4, 5],
            "coefs": ["normal", "uniform"], "penalize_range": [False, True],
            "scoring_metric": ["depth", "adj_depth", "density", "adj_density", "boxed_ratio"],
            "standardize_data": [True, False], "prob_pick_avg_gain": [0.0, 0.5, 1.0], "ntry": [1, 3]}
EIF_BASE = {"ntrees": 200, "sample_size": 256, "ndim": 5, "ntry": 1, "coefs": "normal",
            "prob_pick_avg_gain": 0, "prob_pick_pooled_gain": 0, "random_seed": 42}

def safe(model, params, folds, stage, note):
    try:
        return evaluate_config(model, params, folds, stage, note)
    except Exception as e:   # some isotree option combinations are not allowed; keep a record of that
        print("  skipped (library refused):", params, type(e).__name__, str(e)[:120], flush=True)
        return None

def sample(grid, base, n, seed, extra=None):
    rng = random.Random(seed); seen, out = set(), []
    while len(out) < n:
        c = dict(base); c.update({k: rng.choice(v) for k, v in grid.items()})
        k = json.dumps(c, sort_keys=True)
        if k not in seen: seen.add(k); out.append(c)
    return out

def tune(model, grid, base, n_random, top_k=5):
    print(model, "baseline", round(evaluate_config(model, base, F5, "A", "baseline")["pr_auc_mean"], 4), flush=True)
    for k, vals in grid.items():
        for v in vals:
            c = dict(base); c[k if model != "if" else k] = v
            safe(model, c, F5, "A", f"one-at-a-time {k}={v}")
    res = []
    for c in sample(grid, base, n_random, 42):
        r = safe(model, c, F5, "A", "random grid sample")
        if r: res.append(r); print(round(r["pr_auc_mean"], 4), {k: c[k] for k in grid}, flush=True)
    for r in sorted(res, key=lambda r: -r["pr_auc_mean"])[:top_k]:
        evaluate_config(model, r["params"], F15, "B", "top of stage A")
    evaluate_config(model, base, F15, "B", "baseline")

if __name__ == "__main__":
    which = sys.argv[1]
    if which == "if": tune("if", IF_GRID, IF_BASE, 40)
    else: tune("eif", EIF_GRID, EIF_BASE, 80)
