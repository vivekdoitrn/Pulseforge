"""Pick the best configuration per model from the DEV search logs (15-fold PR-AUC), save stage4/results/best_configs.json."""
import json
from collections import Counter
from stage4 import engine
out = {}
for m in ["rf", "if", "eif"]:
    rows = [json.loads(l) for l in open(engine.RESULTS / f"search_{m}.jsonl")]
    r15 = [r for r in rows if len(r["folds"]) == 15]
    base = next(r for r in r15 if r["note"] == "baseline")
    best = max((r for r in r15 if r["note"] != "baseline"), key=lambda r: r["pr_auc_mean"])
    out[m] = {"params": best["params"], "dev15_pr_auc_mean": best["pr_auc_mean"], "dev15_pr_auc_std": best["pr_auc_std"],
              "baseline_dev15_pr_auc_mean": base["pr_auc_mean"], "n_experiments_logged": len(rows),
              "experiments_by_stage": dict(Counter(r["stage"] for r in rows))}
out["rrcf"] = {"params": {"num_trees": 200, "tree_size": 1024, "random_state": 42, "measure": "disp",
                          "aggregation": "mean_log", "scaler": "standard"},
               "note": "chosen from cached per-tree score matrices (phase3_rrcf_analyze); 15-fold PR-AUC filled in by phase3_rrcf_confirm"}
(engine.RESULTS / "best_configs.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
