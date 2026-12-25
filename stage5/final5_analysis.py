"""STAGE 5 FINAL LOCKED EVALUATION, step 2 - metrics from cached scores only (does not read locked rows; labels via cached row indices).
Configs: base = Stage 2/3 baseline, s4 = Stage 4 tuned, s5 = Stage 5. Thresholds are learned from DEV out-of-fold scores only.
Writes stage5/results/final5_*.csv. Paired bootstrap (2,000 resamples, same rows for every config), Holm over the four main models."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from stage4 import engine, analysis as an
from stage4.final_analysis import holm
from stage5 import engine5 as E
from src.common import binary_metrics

MAIN = ["if", "eif", "rrcf", "rf"]; RESEARCH = ["lof", "ocsvm"]; B = 2000; BUDGETS = [1, 2, 5, 10, 20]

def load(cfg, m):
    f = {"base": f"final_baseline_{m}.npz", "s4": f"final_tuned_{m}.npz", "s5": f"final5_{m}.npz"}[cfg]
    try: z = np.load(engine.CACHE / f)
    except FileNotFoundError: return None
    return z["dev_oof"], z["locked_score"], z["dev_row_index"], z["locked_row_index"]

def main():
    raw = pd.read_csv(engine.DATASET_PATH); y_all = raw["Machine failure"].to_numpy(); flags = engine.load_type_flags()
    S = {(c, m): v for c in ("base", "s4", "s5") for m in MAIN + RESEARCH if (v := load(c, m)) is not None}
    li0 = next(iter(S.values()))[3]
    for k, v in S.items(): assert (v[3] == li0).all(), f"locked row order differs for {k}"
    yl = y_all[li0]; fl = flags.loc[li0]; main_rows, ops, types, budgets = [], [], [], []
    for (c, m), (oof, ls, di, li) in S.items():
        yd = y_all[di]; thr = an.choose_threshold("max_f1", yd, oof); mt = binary_metrics(yl, (ls >= thr).astype(int), ls)
        order = np.argsort(-ls, kind="stable"); kk = int(yl.sum())
        main_rows.append({"config": c, "model": m, "threshold": thr, **{x: mt[x] for x in ("precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn", "n_flagged")},
                          "precision_at_k": float(yl[order[:kk]].mean())})
        for k in an.OPERATING_POINTS:
            t = an.choose_threshold(k, yd, oof); r = an.op_metrics(yl, ls, t)
            ops.append({"config": c, "model": m, "op": k, "attainable_on_dev": r is not None, "threshold": t, **({x: r[x] for x in ("precision", "recall", "f1", "tp", "fp", "fn", "n_flagged")} if r else {})})
        for k in ("max_f1", "budget_5pct"):
            pred = (ls >= an.choose_threshold(k, yd, oof)).astype(int)
            for t_, (hit, n) in an.per_type_recall(fl, pred).items(): types.append({"config": c, "model": m, "op": k, "type": t_, "detected": hit, "n": n, "recall": hit / n})
        for p in BUDGETS:                                   # threshold-free alert budget: flag the top p% highest scores
            kq = int(round(len(yl) * p / 100)); top = order[:kq]; tp = int(yl[top].sum())
            budgets.append({"config": c, "model": m, "budget_pct": p, "flagged": kq, "true_alerts": tp, "false_alarms": kq - tp, "recall": tp / kk, "precision": tp / kq,
                            "false_alarms_per_failure_found": (kq - tp) / tp if tp else np.nan})
    for name, rows in (("main", main_rows), ("operating_points", ops), ("per_type", types), ("alert_budgets", budgets)):
        pd.DataFrame(rows).to_csv(E.RESULTS / f"final5_{name}.csv", index=False)
    rng = np.random.default_rng(42); n = len(yl); idxs = [rng.integers(0, n, n) for _ in range(B)]
    def stats(k, idx):
        oof, ls, di, li = S[k]; yb, sb = yl[idx], ls[idx]; thr = an.choose_threshold("max_f1", y_all[di], oof); pr = sb >= thr
        tp = (pr & (yb == 1)).sum(); fp = (pr & (yb == 0)).sum(); fn = ((~pr) & (yb == 1)).sum()
        return average_precision_score(yb, sb), roc_auc_score(yb, sb), (2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    boots = {k: np.array([stats(k, i) for i in idxs]) for k in S}; rows = []
    for mi, metric in enumerate(["pr_auc", "roc_auc", "f1"]):
        tmp = []
        for m in MAIN:
            if ("s5", m) in S and ("s4", m) in S:
                d = boots[("s5", m)][:, mi] - boots[("s4", m)][:, mi]; lo, hi = np.percentile(d, [2.5, 97.5])
                tmp.append({"comparison": f"stage5 - stage4 ({m})", "model": m, "metric": metric, "mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "p_boot": float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean())))})
        for r, a in zip(tmp, holm([t["p_boot"] for t in tmp])): r["p_holm_over_models"] = float(a)
        rows += tmp
    pd.DataFrame(rows).to_csv(E.RESULTS / "final5_bootstrap.csv", index=False)
    ci = [{"config": c, "model": m, "metric": mt_, "ci_low": float(np.percentile(a[:, i], 2.5)), "ci_high": float(np.percentile(a[:, i], 97.5))} for (c, m), a in boots.items() for i, mt_ in enumerate(["pr_auc", "roc_auc", "f1"])]
    pd.DataFrame(ci).to_csv(E.RESULTS / "final5_ci.csv", index=False)
    print(pd.DataFrame(main_rows).round(3).to_string(index=False))

if __name__ == "__main__": main()
