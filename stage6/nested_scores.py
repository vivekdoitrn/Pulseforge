"""Stage 6 backbone: nested DEV scores for the four models with their frozen Stage 5 configuration.
For each of the 5 outer folds (first DEV repeat) and each model:
  * inner_oof : scores of the outer-TRAIN rows from 5 inner folds (models never saw the row they score) -> used for weights, normalisation, thresholds
  * te_score  : score of the outer-TEST rows from a model fitted on the whole outer-train part -> used only for evaluation
So nothing that decides a weight or threshold has seen the outer-test rows. Resumable; one npz per (model, fold).
Usage: python -m stage6.nested_scores MODEL"""
import sys, time
import numpy as np
from stage4 import engine as e4
from stage5 import scorers
from stage6 import engine6 as E

def path(model, k): return E.CACHE / f"nested_{model}_f{k}.npz"

def run(model: str):
    fs, params = E.config(model); X = E.X_for(fs); y = E.y_dev(); sc = scorers.get_scorer(model, params)
    for k, rep, tr, te in E.outer_folds(5):
        if path(model, k).exists(): continue
        t0 = time.time(); Xtr, ytr = X[tr], y[tr]; oof = np.full(len(tr), np.nan)
        for a, b in e4.inner_folds(ytr, Xtr): oof[b] = sc(Xtr[a], ytr[a], Xtr[b])
        te_score = sc(Xtr, ytr, X[te])
        np.savez_compressed(path(model, k), tr_idx=tr, inner_oof=oof, te_idx=te, te_score=te_score, fs=fs)
        print(model, "fold", k, f"{time.time() - t0:.0f}s", flush=True)

def load(model: str):
    """list over the 5 outer folds of dicts(tr_idx, inner_oof, te_idx, te_score)."""
    out = []
    for k in range(5):
        z = np.load(path(model, k)); out.append({n: z[n] for n in ("tr_idx", "inner_oof", "te_idx", "te_score")})
    return out

if __name__ == "__main__": run(sys.argv[1])
