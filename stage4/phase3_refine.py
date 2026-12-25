"""Phase 3 - Stage C: local refinement around the Stage A/B winners (15 folds each), plus SMOTE/ROS on the best RF.
Still DEV folds only. Every configuration tried is recorded in stage4/results/search_<model>.jsonl."""
import json, random, sys
from stage4.search import evaluate_config
from stage4.phase3_anomaly import safe, IF_BASE, EIF_BASE
F15 = list(range(15))

def rnd(grid, base, n, seed):
    rng = random.Random(seed); seen, out = set(), []
    while len(out) < n:
        c = dict(base); c.update({k: rng.choice(v) for k, v in grid.items()}); k = json.dumps(c, sort_keys=True)
        if k not in seen: seen.add(k); out.append(c)
    return out

def best(model):
    rows = [json.loads(l) for l in open(f"stage4/results/search_{model}.jsonl")]
    rows = [r for r in rows if len(r["folds"]) == 15 and r["note"] != "baseline"]
    return max(rows, key=lambda r: r["pr_auc_mean"])["params"]

def if_refine():
    g = {"max_samples": [1024, 2048, 4096, 6000], "max_features": [0.4, 0.6, 0.8, 1.0], "n_estimators": [200, 500], "bootstrap": [False]}
    for c in rnd(g, IF_BASE, 20, 7): safe("if", c, F15, "C", "local refinement")

def eif_refine():
    b = {**EIF_BASE, "scoring_metric": "depth"}
    g = {"sample_size": [512, 1024, 2048], "ndim": [2, 3], "coefs": ["uniform", "normal"],
         "prob_pick_avg_gain": [0.5, 0.75, 1.0], "ntry": [1, 2, 3], "ntrees": [200]}
    for c in rnd(g, b, 14, 7): safe("eif", c, F15, "C", "local refinement")

def rf_refine():
    b = best("rf"); print("RF refine around", b, flush=True)
    g = {"max_depth": [12, 16, 24, None], "min_samples_split": [5, 10, 20], "min_samples_leaf": [1, 2, 3],
         "max_features": [3, 4, None], "class_weight": [None, {0: 1, 1: 2}, {0: 1, 1: 3}], "n_estimators": [500, 1000]}
    for c in rnd(g, b, 30, 7): evaluate_config("rf", c, F15, "C", "local refinement")
    top = best("rf")
    for kind, ratio in [("ros", 0.1), ("ros", 0.3), ("smote", 0.1), ("smote", 0.3), ("smote", 1.0)]:
        c = dict(top); c.update({"sampling": kind, "sampling_ratio": ratio})
        evaluate_config("rf", c, F15, "C", f"imbalance strategy on best RF ({kind} {ratio})")

if __name__ == "__main__":
    {"if": if_refine, "eif": eif_refine, "rf": rf_refine}[sys.argv[1]]()
