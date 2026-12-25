"""Stage 6 evaluation engine. DEV rows and the Stage 4/5 DEV folds ONLY. This module has no way to load the locked rows
(they were read in Stage 4 and Stage 5 and must not be read again; tests/test_stage6_protocol.py enforces it)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage4 import engine as e4                      # noqa: E402  Stage 4 protocol (unchanged)
from stage5 import engine5 as E5                     # noqa: E402  Stage 5 wrapper (unchanged)
from stage5.final_config import FINAL5               # noqa: E402  the frozen Stage 5 configurations
from stage5.screen import stage4_params              # noqa: E402
from src import features as F                        # noqa: E402

RESULTS = ROOT / "stage6" / "results"; CACHE = ROOT / "stage6" / "cache"; FIG = ROOT / "stage6" / "figures"
for p in (RESULTS / "phase1", CACHE, FIG / "phase1"): p.mkdir(parents=True, exist_ok=True)
MODELS = ["if", "eif", "rrcf", "rf"]; TYPES = E5.TYPES; ORIGINAL = F.ORIGINAL

def dev() -> pd.DataFrame: return E5.dev()
def y_dev() -> np.ndarray: return E5.y_dev()
def folds(): return E5.folds()
def type_flags() -> pd.DataFrame: return E5.type_flags()

def machine_type() -> pd.Series:
    """Machine Type (L/M/H) of the DEV rows. Only the 'Type' column is read, then restricted to DEV rows; Type is known at inference time."""
    t = pd.read_csv(e4.DATASET_PATH, usecols=["Type"])["Type"]
    return t.loc[dev().index].reset_index(drop=True)

def config(model: str):
    """(feature_set, params) of the frozen Stage 5 configuration for `model` - Stage 6 does not change it."""
    c = FINAL5[model]; params = c["params"] or stage4_params(model)
    return c["fs"], {k: v for k, v in params.items() if k != "score"}

def X_for(fs: str) -> np.ndarray: return E5.X_for(fs)

def outer_folds(n: int = 5):
    """The first n of the 15 Stage 4 outer folds (n=5: the five folds of the first repeat, which partition the DEV rows once)."""
    f = [x for x in folds() if x[0] < n]
    if n == 5: assert sorted(np.concatenate([x[3] for x in f]).tolist()) == list(range(len(dev()))), "first 5 folds must partition DEV"
    return f

# ---------------------------------------------------------------- shared helpers for the 15-fold experiments (Experiments 2 and 3)
RRCF_SCREEN = {"num_trees": 100, "tree_size": 256, "random_state": 42, "measure": "disp", "aggregation": "mean_log", "scaler": "standard"}   # as Stage 5 screening

def scorer(model: str, params=None):
    from stage5 import scorers
    if model == "rrcf": params = RRCF_SCREEN if params is None else params
    return scorers.get_scorer(model, params if params is not None else config(model)[1])

def cv_scores(model: str, X: np.ndarray, fold_ids, params=None):
    """Fit on each outer-train part and score the outer-test part. Returns {fold_id: (te_idx, score)}. Same folds as Stage 4/5."""
    y = y_dev(); sc = scorer(model, params); out = {}
    for i, rep, tr, te in folds():
        if i in fold_ids: out[i] = (te, sc(X[tr], y[tr], X[te]))
    return out

def fold_table(model_scores: dict) -> pd.DataFrame:
    """Per-fold PR-AUC / ROC-AUC / recall@5% (e4.metric_row) plus the share of each failure type inside the top-5% scores."""
    y = y_dev(); fl = type_flags().to_numpy(); rows = []
    for i, (te, s) in sorted(model_scores.items()):
        r = e4.metric_row(y[te], s); k = int(round(len(te) * 0.05)); top = np.argsort(-s, kind="stable")[:k]
        for j, t in enumerate(TYPES):
            n = int(fl[te, j].sum()); r[f"recall5_{t}"] = float(fl[te[top], j].sum() / n) if n else np.nan
        rows.append({"fold": i, **r})
    return pd.DataFrame(rows)
