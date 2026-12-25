import json, sys, numpy as np, pandas as pd
from stage5 import engine5 as E
from stage4 import engine as e4
from stage4.evaluate import corrected_paired_t
pd.set_option("display.width", 220)
def table(model, base_fs="F0_original"):
    rows = [json.loads(l) for l in open(E.RESULTS / f"screen_{model}.jsonl")]
    rows = [r for r in rows if r["params"] == rows[0]["params"] and r["note"].startswith("feature-set")]
    base = next(r for r in rows if r["fs"] == base_fs and len(r["folds"]) == len(rows[0]["folds"]))
    out = []
    for r in rows:
        d, t, p = corrected_paired_t(r["per_fold_pr_auc"], base["per_fold_pr_auc"], n_repeats=max(1, len(r["folds"]) // 5)) if r["fs"] != base_fs else (0, 0, 1)
        tr = r["type_recall_at_5pct"]
        out.append({"fs": r["fs"], "nF": len(r["folds"]), "pr_auc": r["pr_auc_mean"], "sd": r["pr_auc_std"], "d_vs_F0": d, "p": p, "roc": r["roc_auc_mean"], "P@K": r["precision_at_k_mean"],
                    "R@5%": r["recall_at_5pct_mean"], **{k: tr[k] for k in E.TYPES}})
    df = pd.DataFrame(out); m = len(df) - 1
    df["p_holm"] = np.minimum(1, df.p * m)  # Bonferroni upper bound on Holm; conservative
    return df
if __name__ == "__main__":
    for m in sys.argv[1:]: print(m); print(table(m).round(3).to_string(index=False))
