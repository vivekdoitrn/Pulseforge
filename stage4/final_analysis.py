"""FINAL LOCKED EVALUATION, step 2 - metrics from the cached locked scores (does not read locked rows itself;
labels come from the cached row indices). Thresholds and calibrators are learned from DEV out-of-fold scores only.
Writes stage4/results/final_*.csv/json and stage4/results/final_curves.npz."""
import json, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
from stage4 import engine, analysis as an
from src.common import binary_metrics, select_threshold_max_f1

MODELS = ["if", "eif", "rrcf", "rf"]; CONFIGS = ["baseline", "tuned"]; B = 2000

def load(config, model):
    z = np.load(engine.CACHE / f"final_{config}_{model}.npz"); return z["dev_oof"], z["locked_score"], z["dev_row_index"], z["locked_row_index"]

def labels():
    raw = pd.read_csv(engine.DATASET_PATH); y = raw["Machine failure"].to_numpy()
    flags = engine.load_type_flags()
    return y, flags

def holm(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(run, 1.0)
    return adj

def main():
    y_all, flags_all = labels(); ops, types, ranks, cms, curves, cal = [], [], [], [], {}, []
    S = {}
    for c in CONFIGS:
        for m in MODELS:
            try: oof, ls, di, li = load(c, m)
            except FileNotFoundError: continue
            S[(c, m)] = (oof, ls, di, li)
    for (c, m), (oof, ls, di, li) in S.items():
        yd, yl = y_all[di], y_all[li]; fl = flags_all.loc[li]
        kinds = an.OPERATING_POINTS + (["threshold_0.5"] if m == "rf" else [])
        for k in kinds:
            thr = 0.5 if k == "threshold_0.5" else an.choose_threshold(k, yd, oof)
            mt = an.op_metrics(yl, ls, thr)
            if mt is None: ops.append({"config": c, "model": m, "op": k, "attainable": False}); continue
            ops.append({"config": c, "model": m, "op": k, "attainable": True, "threshold": thr,
                        **{x: mt[x] for x in ("precision", "recall", "f1", "tp", "fp", "fn", "tn", "n_flagged")}})
            if k in ("max_f1", "budget_5pct"):
                pred = (ls >= thr).astype(int)
                for t, (hit, n) in an.per_type_recall(fl, pred).items():
                    types.append({"config": c, "model": m, "op": k, "type": t, "detected": hit, "n": n, "recall": hit / n})
        thr = an.choose_threshold("max_f1", yd, oof); pred = (ls >= thr).astype(int)
        mt = binary_metrics(yl, pred, ls)
        order = np.argsort(-ls, kind="stable"); kk = int(yl.sum())
        row = {"config": c, "model": m, "threshold_max_f1": thr, "dev_oof_max_f1": select_threshold_max_f1(yd, oof)[1], **{x: mt[x] for x in ("precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn", "n_flagged")},
               "precision_at_k": float(yl[order[:kk]].mean()), **{f"recall_at_{p}pct": float(yl[order[:int(round(len(yl) * p / 100))]].sum() / kk) for p in (2, 5, 10)}}
        cms.append(row)
        p_, r_, _ = precision_recall_curve(yl, ls); f_, t_, _ = roc_curve(yl, ls)
        curves[f"{c}_{m}_pr_precision"], curves[f"{c}_{m}_pr_recall"], curves[f"{c}_{m}_roc_fpr"], curves[f"{c}_{m}_roc_tpr"] = p_, r_, f_, t_
        # where the 'no type flag' failures etc. rank - skipped here (done on DEV in phase 2)
        if m == "rf":
            for name, fn in (("raw", lambda p: p), ("platt", an.fit_calibrator("platt", oof, yd)), ("isotonic", an.fit_calibrator("isotonic", oof, yd))):
                cal.append({"config": c, "method": name, **an.calib_metrics(yl, fn(ls))})
    pd.DataFrame(ops).to_csv(engine.RESULTS / "final_locked_operating_points.csv", index=False)
    pd.DataFrame(types).to_csv(engine.RESULTS / "final_locked_per_type.csv", index=False)
    pd.DataFrame(cms).to_csv(engine.RESULTS / "final_locked_main.csv", index=False)
    pd.DataFrame(cal).to_csv(engine.RESULTS / "final_locked_calibration.csv", index=False)
    np.savez_compressed(engine.RESULTS / "final_curves.npz", **curves)

    # paired bootstrap on the locked rows (same resampled rows for every model/config)
    rng = np.random.default_rng(42); yl = y_all[next(iter(S.values()))[3]]; n = len(yl)
    idxs = [rng.integers(0, n, n) for _ in range(B)]
    def stats(c, m, idx):
        oof, ls, di, li = S[(c, m)]; yb, sb = yl[idx], ls[idx]
        if yb.sum() == 0: return None
        thr = an.choose_threshold("max_f1", y_all[di], oof); pr = (sb >= thr)
        tp = (pr & (yb == 1)).sum(); fp = (pr & (yb == 0)).sum(); fn = ((~pr) & (yb == 1)).sum()
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        return average_precision_score(yb, sb), roc_auc_score(yb, sb), f1
    rows = []; boots = {}
    for k in S:
        boots[k] = np.array([stats(*k, idx) for idx in idxs])
    for metric_i, metric in enumerate(["pr_auc", "roc_auc", "f1"]):
        pvals, tmp = [], []
        for m in MODELS:
            if ("baseline", m) in S and ("tuned", m) in S:
                d = boots[("tuned", m)][:, metric_i] - boots[("baseline", m)][:, metric_i]
                lo, hi = np.percentile(d, [2.5, 97.5]); p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
                tmp.append({"comparison": f"tuned - baseline ({m})", "model": m, "metric": metric, "mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "p_boot": float(p)}); pvals.append(p)
        if tmp:
            for r, a in zip(tmp, holm(pvals)): r["p_holm_over_models"] = float(a)
            rows += tmp
    for a_, b_ in [("rrcf", "eif"), ("rrcf", "if"), ("eif", "if"), ("rf", "rrcf")]:
        if ("tuned", a_) in S and ("tuned", b_) in S:
            for metric_i, metric in enumerate(["pr_auc", "roc_auc", "f1"]):
                d = boots[("tuned", a_)][:, metric_i] - boots[("tuned", b_)][:, metric_i]; lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append({"comparison": f"tuned {a_} - tuned {b_}", "model": f"{a_}-{b_}", "metric": metric, "mean_diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "p_boot": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))})
    pd.DataFrame(rows).to_csv(engine.RESULTS / "final_locked_bootstrap.csv", index=False)
    # bootstrap CIs of each model/config
    ci = []
    for (c, m), arr in boots.items():
        for i, metric in enumerate(["pr_auc", "roc_auc", "f1"]):
            lo, hi = np.percentile(arr[:, i], [2.5, 97.5]); ci.append({"config": c, "model": m, "metric": metric, "ci_low": float(lo), "ci_high": float(hi)})
    pd.DataFrame(ci).to_csv(engine.RESULTS / "final_locked_ci.csv", index=False)
    print(pd.DataFrame(cms).round(3).to_string(index=False))

if __name__ == "__main__":
    main()
