"""Row-order artifact check: leave-one-block-out CV on DEV (10 blocks of 1,000 consecutive rows of the ORIGINAL file order).

Each block is held out in turn; the model trains on the other nine blocks. Compare with the random stratified CV used for
headline numbers. Block 4 (rows 4,000-4,999) holds ~65% of all HDF failures. Nothing is removed or reordered: only the way
the held-out rows are chosen differs. Usage: python -m stage5.grouped_cv MODEL FEATURE_SET [PARAMS_JSON]"""
import json, sys, time
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from stage5 import engine5 as E, scorers
from stage5.screen import stage4_params, RRCF_SCREEN

def run(model, fs, params=None, note=""):
    params = params or (RRCF_SCREEN if model == "rrcf" else stage4_params(model))
    X = E.X_for(fs); y = E.y_dev(); fl = E.type_flags().to_numpy(); g = E.dev()["row_index"].to_numpy() // 1000
    sc = scorers.get_scorer(model, params); pooled = np.zeros(len(y)); per = []; t0 = time.time()
    for b in sorted(set(g)):
        te = g == b; tr = ~te
        s = sc(X[tr], y[tr], X[te]); pooled[te] = s
        per.append({"block": int(b), "n": int(te.sum()), "failures": int(y[te].sum()), "pr_auc": float(average_precision_score(y[te], s)) if y[te].sum() else None,
                    "roc_auc": float(roc_auc_score(y[te], s)) if y[te].sum() else None})
    # recall by type inside the top 5% of each held-out block
    hits = np.zeros(5); n = np.zeros(5)
    for b in sorted(set(g)):
        te = np.flatnonzero(g == b); k = int(round(len(te) * 0.05)); top = te[np.argsort(-pooled[te], kind="stable")[:k]]; sel = np.zeros(len(y), bool); sel[top] = True
        for j in range(5): hits[j] += (sel & (fl[:, j] == 1) & (g == b)).sum(); n[j] += ((fl[:, j] == 1) & (g == b)).sum()
    r = {"model": model, "fs": fs, "params": params, "note": note, "seconds": round(time.time() - t0, 1), "pooled_pr_auc": float(average_precision_score(y, pooled)),
         "pooled_roc_auc": float(roc_auc_score(y, pooled)), "mean_block_pr_auc": float(np.mean([p["pr_auc"] for p in per if p["pr_auc"] is not None])),
         "block4_pr_auc": next(p["pr_auc"] for p in per if p["block"] == 4), "per_block": per,
         "type_recall_at_5pct_per_block": {t: float(hits[j] / n[j]) if n[j] else None for j, t in enumerate(E.TYPES)}}
    with open(E.RESULTS / "grouped_cv.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
    print(model, fs, f"pooled PR-AUC {r['pooled_pr_auc']:.3f}  block4 {r['block4_pr_auc']:.3f}  HDF recall@5% {r['type_recall_at_5pct_per_block']['HDF']}", flush=True)
    return r

if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else None)
