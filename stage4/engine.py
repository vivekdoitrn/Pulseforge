"""Stage 4 evaluation engine (DEV / LOCKED protocol).

DEV    = the 7,000 Stage 2 training rows. ALL tuning, threshold and calibration work happens here.
LOCKED = the 3,000 Stage 3 test rows. Only `stage4/final_locked_eval.py` may call `load_locked()`.
         (tests/test_stage4_protocol.py checks this with a static scan.)

Outer evaluation = RepeatedStratifiedKFold(5 folds x 3 repeats, random_state=42) on DEV:
15 folds, identical for every model. In each fold a model fits on 5,600 rows and is scored on 1,400.
Anomaly detectors fit on the NORMAL rows of the fold's training part only.

Failure-type flags (TWF, HDF, PWF, OSF, RNF) are loaded ONLY by `load_type_flags()`, for reporting
and the label-sensitivity analysis. They are never model inputs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import common  # noqa: E402
from src.common import FEATURES, DATASET_PATH, make_split  # noqa: E402

N_SPLITS, N_REPEATS, CV_SEED = 5, 3, 42
RESULTS = ROOT / "stage4" / "results"
CACHE = ROOT / "stage4" / "cache"
TYPE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def load_dev() -> pd.DataFrame:
    """The 7,000 development rows (features + label + row_index). Test rows are not in this table."""
    s = make_split()
    out = s.X_train.copy()
    out["actual_failure"] = s.y_train
    out["row_index"] = out.index
    return out.sort_index()


def load_locked() -> pd.DataFrame:
    """The 3,000 locked test rows. Call ONLY from final_locked_eval.py."""
    s = make_split()
    out = s.X_test.copy()
    out["actual_failure"] = s.y_test
    out["row_index"] = out.index
    return out.sort_index()


def load_type_flags() -> pd.DataFrame:
    """TWF..RNF flags by row_index. For evaluation/reporting only, never model inputs."""
    raw = pd.read_csv(DATASET_PATH)
    flags = raw[TYPE_COLS].astype(int)
    flags.index = np.arange(len(raw))
    flags.index.name = "row_index"
    return flags


def folds(dev: pd.DataFrame):
    """Yield (fold_id, repeat, train_pos, test_pos) - positions into `dev`. Same for all models."""
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=CV_SEED)
    for i, (tr, te) in enumerate(rskf.split(dev[FEATURES], dev["actual_failure"])):
        yield i, i // N_SPLITS, tr, te


def inner_folds(y: np.ndarray, X: np.ndarray, seed: int = CV_SEED, n_splits: int = 5):
    """Inner CV inside one outer training part (for thresholds / calibration)."""
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y))


def metric_row(y, score) -> dict:
    """Threshold-free metrics + precision@K and recall at fixed alert budgets."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(int); score = np.asarray(score)
    order = np.argsort(-score, kind="stable")
    out = {"pr_auc": float(average_precision_score(y, score)), "roc_auc": float(roc_auc_score(y, score))}
    k_true = int(y.sum())
    out["precision_at_k"] = float(y[order[:k_true]].mean())  # K = number of true failures
    for pct in (2, 5, 10):
        k = int(round(len(y) * pct / 100))
        out[f"recall_at_{pct}pct"] = float(y[order[:k]].sum() / max(k_true, 1))
    return out


def label_variants(dev: pd.DataFrame) -> dict:
    """Alternative interpretations of the target, for the Phase 2 sensitivity analysis ONLY.
    Returns {name: (y, keep)}: y = 0/1 target, keep = boolean mask of rows that are used (False = dropped).
    The dataset file and `actual_failure` are never changed; the original labels are variant "L0".

      L0  original labels
      L1  failure if ANY type flag (TWF/HDF/PWF/OSF/RNF) is set OR the original label is 1
          (18 RNF-flagged rows labelled normal become failures)
      L2  drop the 19 RNF-flagged rows
      L3  drop all 27 rows with inconsistent labels (9 failures with no type flag + 18 RNF-flagged non-failures)
      L4  failure only if one of the four rule-type flags (TWF/HDF/PWF/OSF) is set
          (the 9 no-flag failures and the RNF-only failure become non-failures)
    """
    f = load_type_flags().loc[dev.index]
    y0 = dev["actual_failure"].to_numpy(); fl = f.to_numpy()
    any_flag = fl.max(axis=1) == 1
    no_flag_fail = (y0 == 1) & ~any_flag
    rnf_normal = (f["RNF"].to_numpy() == 1) & (y0 == 0)
    four = f[["TWF", "HDF", "PWF", "OSF"]].to_numpy().max(axis=1) == 1
    keep_all = np.ones(len(dev), bool)
    return {
        "L0": (y0, keep_all),
        "L1": (((y0 == 1) | any_flag).astype(int), keep_all),
        "L2": (y0, f["RNF"].to_numpy() == 0),
        "L3": (y0, ~(no_flag_fail | rnf_normal)),
        "L4": (four.astype(int), keep_all),
    }
