"""Baseline vs tuned on the DEV folds: per-fold metrics and Nadeau-Bengio corrected paired t-tests.
RRCF tuned has inner scores on folds 0-4 only (cost); its PR-AUC is also compared on all 15 folds from the cached score matrices."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from stage4 import engine, evaluate as ev

def main():
    dev, X, y = ev.dev_arrays(); rows = []; folds_te = {i: te for i, _, _, te in engine.folds(dev)}
    for m in ["if", "eif", "rrcf", "rf"]:
        b = ev.per_fold_table(m, "baseline", y); t = ev.per_fold_table(m, "tuned", y); n = len(t); b = b[b.fold < n]
        for c in ["pr_auc", "roc_auc", "f1", "precision", "recall", "precision_at_k", "recall_at_5pct"]:
            d, tt, p = ev.corrected_paired_t(t[c].values, b[c].values, n_repeats=max(1, n // 5))
            rows.append({"model": m, "metric": c, "n_folds": n, "baseline_mean": b[c].mean(), "baseline_std": b[c].std(ddof=1),
                         "tuned_mean": t[c].mean(), "tuned_std": t[c].std(ddof=1), "mean_diff": d, "t": tt, "p_corrected": p,
                         "folds_improved": int((t[c].values > b[c].values).sum())})
    # RRCF PR-AUC on all 15 folds from cached matrices (mean of log1p over 200 trees)
    base = ev.per_fold_table("rrcf", "baseline", y)
    pa = [average_precision_score(y[folds_te[i]], np.log1p(np.load(engine.CACHE / "rrcf_mat" / f"s1024_disp_standard_n200_fold{i:02d}.npy")).mean(0)) for i in range(15)]
    ra = [roc_auc_score(y[folds_te[i]], np.log1p(np.load(engine.CACHE / "rrcf_mat" / f"s1024_disp_standard_n200_fold{i:02d}.npy")).mean(0)) for i in range(15)]
    for name, a, bb in (("pr_auc", pa, base.pr_auc.values), ("roc_auc", ra, base.roc_auc.values)):
        d, tt, p = ev.corrected_paired_t(np.array(a), bb)
        rows.append({"model": "rrcf", "metric": name + "_15folds", "n_folds": 15, "baseline_mean": bb.mean(), "baseline_std": bb.std(ddof=1), "tuned_mean": np.mean(a),
                     "tuned_std": np.std(a, ddof=1), "mean_diff": d, "t": tt, "p_corrected": p, "folds_improved": int((np.array(a) > bb).sum())})
    df = pd.DataFrame(rows); df.to_csv(engine.RESULTS / "phase3_dev_baseline_vs_tuned.csv", index=False)
    print(df[df.metric.isin(["pr_auc", "pr_auc_15folds", "roc_auc", "f1"])].round(4).to_string(index=False))

if __name__ == "__main__":
    main()
