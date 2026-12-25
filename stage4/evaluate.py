"""Evaluation helpers on cached fold scores: operating-point metrics, summaries, corrected paired t-test."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy import stats
from stage4 import engine
from stage4.engine import FEATURES
from stage4 import run_cv
from src.common import select_threshold_max_f1, binary_metrics


def dev_arrays():
    dev = engine.load_dev()
    return dev, dev[FEATURES].to_numpy(), dev["actual_failure"].to_numpy()


def per_fold_table(model, tag, y_dev, threshold_fn=None) -> pd.DataFrame:
    """One row per outer fold: threshold-free metrics + metrics at the Stage 3-style threshold
    (max-F1 on the fold's inner-OOF scores, applied to the held-out fold)."""
    threshold_fn = threshold_fn or (lambda y, s: select_threshold_max_f1(y, s)[0])
    rows = []
    for i, d in enumerate(run_cv.load(model, tag)):
        ytr, yte = y_dev[d["train_pos"]], y_dev[d["test_pos"]]
        thr = threshold_fn(ytr, d["inner_oof"])
        pred = (d["test_score"] >= thr).astype(int)
        m = binary_metrics(yte, pred, d["test_score"])
        r = {"fold": i, "repeat": i // engine.N_SPLITS, "threshold": thr,
             **{k: m[k] for k in ("precision", "recall", "f1", "tn", "fp", "fn", "tp", "n_flagged")},
             **engine.metric_row(yte, d["test_score"])}
        rows.append(r)
    return pd.DataFrame(rows)


def mean_std(df: pd.DataFrame, cols) -> dict:
    return {c: (float(df[c].mean()), float(df[c].std(ddof=1))) for c in cols}


def corrected_paired_t(a: np.ndarray, b: np.ndarray, n_train=5600, n_test=1400, n_repeats=engine.N_REPEATS):
    """Nadeau-Bengio corrected resampled t-test on per-fold differences a-b (J = number of folds).
    Correction factor (1/J + n_test/n_train) accounts for overlapping training sets."""
    d = np.asarray(a) - np.asarray(b); J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), float("nan"), 0.0 if d.mean() == 0 else float("nan")
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), J - 1)
    return float(d.mean()), float(t), float(p)
