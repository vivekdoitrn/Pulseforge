"""Controlled hyper-parameter search on DEV folds only (never the locked rows).

`evaluate_config(model, params, fold_ids)` fits on each outer fold's training part, scores its held-out part and
returns threshold-free metrics (PR-AUC is the primary screening metric). Results are appended to
stage4/results/search_<model>.jsonl, keyed by (params, folds), so a search can be stopped and resumed and every
experiment that was run stays on record (including the ones that were worse than the baseline).
"""
from __future__ import annotations
import json, time
import numpy as np
from stage4 import engine, run_cv
from stage4.engine import FEATURES

_DEV = None
def _dev():
    global _DEV
    if _DEV is None:
        d = engine.load_dev(); _DEV = (d, d[FEATURES].to_numpy(), d["actual_failure"].to_numpy(), list(engine.folds(d)))
    return _DEV

def evaluate_config(model, params, fold_ids, stage="", note=""):
    key = json.dumps({"model": model, "params": params, "folds": list(fold_ids)}, sort_keys=True, default=str)
    path = engine.RESULTS / f"search_{model}.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["key"] == key:
                return r
    dev, X, y, fl = _dev()
    scorer = run_cv.get_scorer(model, params); t = time.time(); rows = []
    for i, rep, tr, te in fl:
        if i in fold_ids:
            rows.append(engine.metric_row(y[te], scorer(X[tr], y[tr], X[te])))
    r = {"key": key, "model": model, "params": params, "folds": list(fold_ids), "stage": stage, "note": note,
         "seconds": round(time.time() - t, 1),
         **{f"{k}_mean": float(np.mean([x[k] for x in rows])) for k in rows[0]},
         **{f"{k}_std": float(np.std([x[k] for x in rows], ddof=1)) for k in rows[0]},
         "per_fold_pr_auc": [x["pr_auc"] for x in rows]}
    with open(path, "a") as f:
        f.write(json.dumps(r) + "\n")
    return r
