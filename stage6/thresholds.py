"""Stage 6, Experiment 4: threshold optimisation. Also the shared threshold/metric helpers used by ensemble.py and type_aware.py.

Objective: compare ways of choosing the decision threshold of each EXISTING model and show the precision/recall/false-alarm cost of each.
Data: DEV rows only. For every outer fold the threshold is chosen on the outer-train rows' inner out-of-fold scores and then applied to the
outer-test rows, which played no part in choosing it (stage6/nested_scores.py). Models and their Stage 5 configurations are not changed.
Predeclared rules (all use outer-train scores only): max F1 (the Stage 5 rule), max F2, max F0.5, recall >= 0.8, recall >= 0.9, precision >= 0.5,
minimum expected cost at FN:FP cost ratios 10 and 50, and fixed alert budgets of 2% and 5% of rows.
Usage: python -m stage6.thresholds"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_curve
from stage6 import engine6 as E, nested_scores as N

RULES = ["max_f1", "max_f2", "max_f0.5", "recall>=0.8", "recall>=0.9", "precision>=0.5", "cost_FN10", "cost_FN50", "budget_2pct", "budget_5pct"]

def _fbeta_thr(y, s, beta):
    p, r, t = precision_recall_curve(y, s); p, r = p[:-1], r[:-1]; f = (1 + beta**2) * p * r / np.maximum(beta**2 * p + r, 1e-12); return float(t[int(np.argmax(f))])
def _recall_thr(y, s, target):
    p, r, t = precision_recall_curve(y, s); ok = np.flatnonzero(r[:-1] >= target); return float(t[ok.max()]) if len(ok) else float(t[0])   # highest threshold that still reaches the target
def _precision_thr(y, s, target):
    p, r, t = precision_recall_curve(y, s); ok = np.flatnonzero(p[:-1] >= target); return float(t[ok.min()]) if len(ok) else float("inf")   # lowest threshold (most recall) that keeps the precision
def _cost_thr(y, s, c_fn):
    o = np.argsort(-s, kind="stable"); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys); P = ys.sum(); cost = c_fn * (P - tp) + fp
    last = np.r_[s[o][1:] != s[o][:-1], True]; idx = np.flatnonzero(last); k = idx[int(np.argmin(cost[idx]))]
    return float(s[o][k]) if cost[k] < c_fn * P else float("inf")      # no alerts at all if that is cheaper
def _budget_thr(y, s, pct): return float(np.quantile(s, 1 - pct / 100))

def choose(rule, y, s):
    return {"max_f1": lambda: _fbeta_thr(y, s, 1), "max_f2": lambda: _fbeta_thr(y, s, 2), "max_f0.5": lambda: _fbeta_thr(y, s, 0.5),
            "recall>=0.8": lambda: _recall_thr(y, s, 0.8), "recall>=0.9": lambda: _recall_thr(y, s, 0.9), "precision>=0.5": lambda: _precision_thr(y, s, 0.5),
            "cost_FN10": lambda: _cost_thr(y, s, 10), "cost_FN50": lambda: _cost_thr(y, s, 50), "budget_2pct": lambda: _budget_thr(y, s, 2), "budget_5pct": lambda: _budget_thr(y, s, 5)}[rule]()

def counts(y, pred):
    y = np.asarray(y).astype(int); pred = np.asarray(pred).astype(bool); tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum()); return tp, fp, fn, tn

def metrics(y, pred):
    tp, fp, fn, tn = counts(y, pred); prec = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1, "false_alarm_rate": fp / max(fp + tn, 1), "alerts_per_1000": 1000 * (tp + fp) / len(y)}

def boot_ci(y, pred, key, B=2000, seed=42):
    rng = np.random.default_rng(seed); n = len(y); v = []
    for _ in range(B):
        i = rng.integers(0, n, n); m = metrics(y[i], pred[i]); v.append(m[key])
    v = np.array(v, float); return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))

def run():
    y = E.y_dev(); data = {m: N.load(m) for m in E.MODELS}; rows, fold_rows, cost_rows, pr_rows = [], [], [], []
    for m in E.MODELS:
        yte_all = np.concatenate([y[f["te_idx"]] for f in data[m]]); ste_all = np.concatenate([f["te_score"] for f in data[m]])
        p, r, _ = precision_recall_curve(yte_all, ste_all); step = max(1, len(p) // 400)
        pr_rows += [{"model": m, "precision": a, "recall": b} for a, b in zip(p[::step], r[::step])]
        for rule in RULES:
            pred_all = []; thr_list = []
            for k, f in enumerate(data[m]):
                ytr = y[f["tr_idx"]]; thr = choose(rule, ytr, f["inner_oof"]); pred = f["te_score"] >= thr; yte = y[f["te_idx"]]; mt = metrics(yte, pred)
                train_rate = float((f["inner_oof"] >= thr).mean()); test_rate = float(pred.mean()); thr_list.append(thr); pred_all.append(pred)
                fold_rows.append({"model": m, "rule": rule, "fold": k, "threshold": thr, "train_alert_rate": train_rate, "test_alert_rate": test_rate, **mt})
            pred_all = np.concatenate(pred_all); mt = metrics(yte_all, pred_all); out = {"model": m, "rule": rule, **mt, "threshold_mean": float(np.mean(thr_list)), "threshold_sd": float(np.std(thr_list))}
            for key in ("precision", "recall", "f1"): lo, hi = boot_ci(yte_all, pred_all, key); out[f"{key}_ci"] = f"{lo:.3f}-{hi:.3f}"
            rows.append(out)
        for c in (1, 2, 5, 10, 20, 50, 100):          # expected cost per 1,000 rows when the cost ratio FN:FP is c and the threshold is re-chosen for that ratio
            tot = 0.0
            for f in data[m]:
                thr = _cost_thr(y[f["tr_idx"]], f["inner_oof"], c); yt = y[f["te_idx"]]; mt = metrics(yt, f["te_score"] >= thr); tot += c * mt["fn"] + mt["fp"]
            cost_rows.append({"model": m, "cost_ratio_FN_to_FP": c, "cost_per_1000_rows": 1000 * tot / len(yte_all),
                              "cost_no_alerts_per_1000": 1000 * c * yte_all.sum() / len(yte_all)})
    d = E.RESULTS / "phase1"; pd.DataFrame(rows).to_csv(d / "thresholds_rules.csv", index=False); pd.DataFrame(fold_rows).to_csv(d / "thresholds_folds.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(d / "thresholds_cost_curve.csv", index=False); pd.DataFrame(pr_rows).to_csv(d / "thresholds_pr_curves.csv", index=False)
    pd.set_option("display.width", 220); print(pd.DataFrame(rows)[["model", "rule", "tp", "fp", "fn", "precision", "recall", "f1", "false_alarm_rate", "threshold_sd"]].round(3).to_string(index=False))

if __name__ == "__main__": run()
