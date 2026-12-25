"""Phase 3 - Random Forest. Stage A: random sample of the grid, 5 folds (repeat 0). Stage B: best few + baseline, 15 folds."""
import itertools, json, random, sys
from stage4.search import evaluate_config

GRID = {
    "n_estimators": [200, 500],
    "max_depth": [None, 6, 10, 16],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5, 10],
    "max_features": ["sqrt", 3, None],
    "class_weight": [None, "balanced", "balanced_subsample", {0: 1, 1: 5}, {0: 1, 1: 10}],
}
BASE = {"n_estimators": 200, "class_weight": "balanced", "random_state": 42}
F5, F15 = list(range(5)), list(range(15))

def main(n_random=60, top_k=6):
    print("baseline", round(evaluate_config("rf", BASE, F5, "A", "baseline")["pr_auc_mean"], 4), flush=True)
    rng = random.Random(42); seen, cfgs = set(), []
    while len(cfgs) < n_random:
        c = {k: rng.choice(v) for k, v in GRID.items()}; c["random_state"] = 42
        k = json.dumps(c, sort_keys=True)
        if k not in seen: seen.add(k); cfgs.append(c)
    res = []
    for c in cfgs:
        r = evaluate_config("rf", c, F5, "A", "random grid sample"); res.append(r)
        print(round(r["pr_auc_mean"], 4), c, flush=True)
    # one-at-a-time sensitivity around the baseline (so each parameter's effect can be read on its own)
    for k, vals in GRID.items():
        for v in vals:
            c = dict(BASE); c[k] = v
            evaluate_config("rf", c, F5, "A", f"one-at-a-time {k}={v}")
    # imbalance strategies on top of baseline forest (resampling happens inside each training fold only)
    for kind, ratio in [("ros", 0.1), ("ros", 0.3), ("ros", 1.0)]:
        for cw in (None, "balanced"):
            c = {"n_estimators": 200, "class_weight": cw, "random_state": 42, "sampling": kind, "sampling_ratio": ratio}
            evaluate_config("rf", c, F5, "A", "imbalance strategy")
    top = sorted(res, key=lambda r: -r["pr_auc_mean"])[:top_k]
    for r in top:
        evaluate_config("rf", r["params"], F15, "B", "top of stage A")
    evaluate_config("rf", BASE, F15, "B", "baseline")

if __name__ == "__main__":
    main()
