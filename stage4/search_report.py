import json, sys, pandas as pd
m = sys.argv[1]
rows = [json.loads(l) for l in open(f"stage4/results/search_{m}.jsonl")]
df = pd.DataFrame([{"stage": r["stage"], "note": r["note"], "nf": len(r["folds"]), "pr_auc": r["pr_auc_mean"], "sd": r["pr_auc_std"],
                    "roc": r["roc_auc_mean"], "pk": r["precision_at_k_mean"], "params": json.dumps(r["params"])[:150]} for r in rows])
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 150)
for st, n in (("B", 15), ("A", 12)):
    d = df[df.stage == st].sort_values("pr_auc", ascending=False).head(n)
    print(f"--- stage {st} top {n}"); print(d[["nf", "pr_auc", "sd", "roc", "pk", "note", "params"]].round(4).to_string(index=False))
print("baseline A:", df[(df.stage == "A") & (df.note == "baseline")].pr_auc.round(4).tolist())
