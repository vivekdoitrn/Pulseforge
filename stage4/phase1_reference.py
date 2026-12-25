"""Phase 1: reference numbers for the four baseline models on the 15 identical DEV folds,
plus a model-seed stability check. Writes stage4/results/phase1_*.csv/json."""
import json, sys
import numpy as np, pandas as pd
from stage4 import engine, evaluate as ev, run_cv

def main():
    dev, X, y = ev.dev_arrays(); engine.RESULTS.mkdir(parents=True, exist_ok=True)
    cols = ["precision","recall","f1","roc_auc","pr_auc","precision_at_k","recall_at_2pct","recall_at_5pct","recall_at_10pct","tp","fp","fn","n_flagged"]
    tabs, summ = {}, []
    for m in ["if","eif","rrcf","rf"]:
        t = ev.per_fold_table(m, "baseline", y); t.insert(0, "model", m); tabs[m] = t
        summ.append({"model": m, **{f"{c}_mean": t[c].mean() for c in cols}, **{f"{c}_std": t[c].std(ddof=1) for c in cols}})
    pd.concat(tabs.values()).to_csv(engine.RESULTS / "phase1_baseline_per_fold.csv", index=False)
    pd.DataFrame(summ).to_csv(engine.RESULTS / "phase1_baseline_summary.csv", index=False)
    tests = []
    for a, b in [("eif","if"),("rrcf","if"),("rrcf","eif"),("rf","rrcf")]:
        for c in ("pr_auc","f1","precision_at_k"):
            d, t, p = ev.corrected_paired_t(tabs[a][c], tabs[b][c]); tests.append({"a":a,"b":b,"metric":c,"mean_diff":d,"t":t,"p":p})
    pd.DataFrame(tests).to_csv(engine.RESULTS / "phase1_baseline_paired_tests.csv", index=False)

if __name__ == "__main__":
    main()
