"""Phases 4-6 helpers (operating points, failure-type recall, calibration). Offline: work on cached scores only.
Every threshold / calibrator is learned from TRAINING-side data (the fold's inner out-of-fold scores)."""
from __future__ import annotations
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, precision_recall_curve, average_precision_score, roc_auc_score
from src.common import binary_metrics

OPERATING_POINTS = ["max_f1", "max_f2", "max_f0.5", "recall>=0.8", "recall>=0.9", "precision>=0.5", "precision>=0.8",
                    "budget_2pct", "budget_5pct", "budget_10pct", "cost_FN10:FP1"]

def _pr(y, s):
    p, r, t = precision_recall_curve(y, s); return p[:-1], r[:-1], t

def choose_threshold(kind: str, y, s) -> float:
    """Threshold from (y, s) = TRAINING-side labels and scores only. A row is flagged if score >= threshold.
    Returns nan when the target is unattainable on those scores."""
    p, r, t = _pr(y, s)
    if kind.startswith("max_f"):
        b = float(kind[5:]); den = b * b * p + r
        f = np.divide((1 + b * b) * p * r, den, out=np.zeros_like(den), where=den > 0)
        return float(t[int(np.argmax(f))])
    if kind.startswith("recall>="):
        ok = np.flatnonzero(r >= float(kind[8:]))
        return float(t[ok[np.argmax(p[ok])]]) if len(ok) else np.nan       # best precision among points meeting the recall target
    if kind.startswith("precision>="):
        ok = np.flatnonzero(p >= float(kind[11:]))
        return float(t[ok[np.argmax(r[ok])]]) if len(ok) else np.nan       # best recall among points meeting the precision target
    if kind.startswith("budget_"):
        pct = float(kind[7:].replace("pct", "")); return float(np.quantile(s, 1 - pct / 100))
    if kind.startswith("cost_FN"):
        fn_cost = float(kind.split("FN")[1].split(":")[0]); n_pos = y.sum()
        cost = fn_cost * (n_pos - r * n_pos) + (r * n_pos / np.maximum(p, 1e-12) - r * n_pos)   # FN*c + FP
        return float(t[int(np.argmin(cost))])
    raise ValueError(kind)

def op_metrics(y, s, thr):
    if not np.isfinite(thr):
        return None
    return binary_metrics(y, (s >= thr).astype(int), s)

def per_type_recall(flags: pd.DataFrame, pred: np.ndarray) -> dict:
    out = {}
    for c in flags.columns:
        m = flags[c].to_numpy() == 1
        out[c] = (int(pred[m].sum()), int(m.sum()))
    return out

# ---- calibration ----
def _logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def fit_calibrator(kind, p_train_oof, y_train):
    if kind == "platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p_train_oof).reshape(-1, 1), y_train)
        return lambda p: lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
    if kind == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_train_oof, y_train)
        return lambda p: iso.predict(p)
    raise ValueError(kind)

def ece(y, p, bins=10, strategy="quantile"):
    """Expected calibration error. quantile bins (equal counts) because failures are rare."""
    p = np.asarray(p); y = np.asarray(y)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1)) if strategy == "quantile" else np.linspace(0, 1, bins + 1)
    idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, bins - 1); tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): tot += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(tot)

def calib_metrics(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {"brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])), "ece_quantile10": ece(y, p),
            "ece_width10": ece(y, p, strategy="width"), "mean_pred": float(p.mean()), "observed_rate": float(np.mean(y)),
            "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}
