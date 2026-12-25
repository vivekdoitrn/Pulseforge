"""Run one model configuration over the 15 outer folds and cache all scores (resumable).

For every outer fold i the cache holds
  test_score   : score of each of the fold's 1,400 held-out rows (model fit on the fold's training part)
  inner_oof    : out-of-fold score of each of the fold's 5,600 training rows (5-fold inner CV inside the
                 training part). Thresholds and calibrators are later learned from THIS, never from test_score.
Nothing here reads the locked rows.

Usage: python -m stage4.run_cv --model rrcf --tag baseline [--params '{"num_trees":100}'] [--folds 0-4]
"""
from __future__ import annotations

import argparse, json, time
import numpy as np

from stage4 import engine
from stage4.engine import FEATURES, CACHE


def resample_training(X, y, kind, ratio, seed):
    """Imbalance handling applied to the TRAINING rows of one fit only (never to rows that will be scored).
    kind: "none" | "ros" (random oversampling of failures up to minority/majority = ratio) | "smote" (imbalanced-learn)."""
    if kind == "none":
        return X, y
    rng = np.random.default_rng(seed)
    n_major = int((y == 0).sum()); target = int(round(ratio * n_major)); pos = np.flatnonzero(y == 1)
    if kind == "ros":
        extra = rng.choice(pos, size=max(target - len(pos), 0), replace=True)
        idx = np.concatenate([np.arange(len(y)), extra])
        return X[idx], y[idx]
    if kind == "smote":
        from imblearn.over_sampling import SMOTE
        return SMOTE(sampling_strategy=ratio, random_state=seed, k_neighbors=5).fit_resample(X, y)
    raise ValueError(kind)


def get_scorer(model: str, params: dict | None):
    """Return fit_score(X_fit, y_fit, X_query) -> scores (higher = more failure-like)."""
    if model == "if":
        from src import anomaly_model_if as m
        return lambda Xf, yf, Xq: m.score_fn(Xf[yf == 0], Xq, params or m.BASELINE_PARAMS)
    if model == "eif":
        from src import anomaly_model_eif as m
        return lambda Xf, yf, Xq: m.score_fn(Xf[yf == 0], Xq, params or m.BASELINE_PARAMS)
    if model == "rrcf":
        from src import anomaly_model_rrcf as m
        return lambda Xf, yf, Xq: m.score_fn(Xf[yf == 0], Xq, params or m.BASELINE_PARAMS)
    if model == "rf":
        from src import failure_model_rf as m
        p = dict(params or m.BASELINE_PARAMS)
        sampling = p.pop("sampling", "none"); ratio = p.pop("sampling_ratio", None)
        def rf(Xf, yf, Xq):
            Xf2, yf2 = resample_training(Xf, yf, sampling, ratio, p.get("random_state", 42))  # training rows only
            f = m._new_forest(p).fit(Xf2, yf2)
            return f.predict_proba(Xq)[:, int(np.flatnonzero(f.classes_ == 1)[0])]
        return rf
    raise ValueError(model)


def run(model, tag, params=None, fold_ids=None, with_inner=True, labels="L0"):
    dev = engine.load_dev()
    X = dev[FEATURES].to_numpy(); y, keep = engine.label_variants(dev)[labels]
    scorer = get_scorer(model, params)
    out = CACHE / f"{tag}_{model}"; out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps(params or "BASELINE_PARAMS", indent=1, default=str))
    for i, rep, tr, te in engine.folds(dev):
        if fold_ids is not None and i not in fold_ids:
            continue
        f = out / f"fold{i:02d}.npz"
        if f.exists():
            continue
        t = time.time()
        trk = tr[keep[tr]]          # rows dropped by a label variant are not used for fitting (L0: none dropped)
        test_score = scorer(X[trk], y[trk], X[te])
        inner = np.full(len(tr), np.nan)
        if with_inner:
            kpos = np.flatnonzero(keep[tr])
            for a, b in engine.inner_folds(y[trk], X[trk]):
                inner[kpos[b]] = scorer(X[trk][a], y[trk][a], X[trk][b])
        np.savez_compressed(f, train_pos=tr, test_pos=te, test_score=test_score, inner_oof=inner)
        print(f"{tag}/{model} fold {i} done in {time.time()-t:.0f}s", flush=True)


def load(model, tag):
    """All cached outer folds for (model, tag), in fold order (a partial cache, e.g. RRCF tuned on folds 0-4, is allowed)."""
    d = CACHE / f"{tag}_{model}"
    files = sorted(d.glob("fold*.npz"))
    return [dict(np.load(f)) for f in files]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--params"); ap.add_argument("--folds"); ap.add_argument("--no-inner", action="store_true"); ap.add_argument("--labels", default="L0")
    a = ap.parse_args()
    ids = None
    if a.folds:
        lo, _, hi = a.folds.partition("-"); ids = set(range(int(lo), int(hi or lo) + 1))
    run(a.model, a.tag, json.loads(a.params) if a.params else None, ids, not a.no_inner, a.labels)
