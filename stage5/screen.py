"""Stage 5 feature-set screening on the 15 DEV folds (never the locked rows).

For one model + parameter set + feature set, fit each outer fold's training part (anomaly detectors: normal rows only),
score its held-out part, and record threshold-free metrics and recall by failure type inside the top 5% of scores.
Results are appended to stage5/results/screen_<model>.jsonl (resumable, every experiment stays on record).
Usage: python -m stage5.screen MODEL [FOLDS e.g. 0-14] [FEATURE_SET ...]
"""
from __future__ import annotations
import hashlib, json, sys, time
import numpy as np
from stage4 import engine as e4
from stage5 import scorers as run_cv
from stage5 import engine5 as E
from src import features as F

RRCF_SCREEN = {"num_trees": 100, "tree_size": 256, "random_state": 42, "measure": "disp", "aggregation": "mean_log", "scaler": "standard"}

def stage4_params(model):
    import importlib
    mod = {"if": "src.anomaly_model_if", "eif": "src.anomaly_model_eif", "rrcf": "src.anomaly_model_rrcf", "rf": "src.failure_model_rf"}[model]
    m = importlib.import_module(mod); return dict(getattr(m, "STAGE4_PARAMS", m.PARAMS))

def _key(model, params, fs, folds, labels="L0"):
    return hashlib.md5(json.dumps({"m": model, "p": params, "fs": fs, "f": sorted(folds), "l": labels}, sort_keys=True, default=str).encode()).hexdigest()[:12]

def evaluate(model, params, fs, fold_ids, note="", save_scores=True):
    key = _key(model, params, fs, fold_ids)
    path = E.RESULTS / f"screen_{model}.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["key"] == key: return r
    X = E.X_for(fs); y = E.y_dev(); flags = E.type_flags().to_numpy(); scorer = run_cv.get_scorer(model, params)
    rows = []; hits = np.zeros(5); n = np.zeros(5); t0 = time.time(); sdir = E.CACHE / "screen" / f"{model}_{key}"
    sdir.mkdir(parents=True, exist_ok=True)
    for i, rep, tr, te in E.folds():
        if i not in fold_ids: continue
        f = sdir / f"fold{i:02d}.npy"
        if f.exists(): s = np.load(f)
        else:
            s = scorer(X[tr], y[tr], X[te])
            if save_scores: np.save(f, s)
        rows.append(e4.metric_row(y[te], s))
        k = int(round(len(te) * 0.05)); top = np.argsort(-s, kind="stable")[:k]; sel = np.zeros(len(te), bool); sel[top] = True
        fl = flags[te]
        for j in range(5): hits[j] += (sel & (fl[:, j] == 1)).sum(); n[j] += (fl[:, j] == 1).sum()
    r = {"key": key, "model": model, "fs": fs, "params": params, "folds": sorted(fold_ids), "note": note, "seconds": round(time.time() - t0, 1),
         **{f"{k}_mean": float(np.mean([x[k] for x in rows])) for k in rows[0]}, **{f"{k}_std": float(np.std([x[k] for x in rows], ddof=1)) for k in rows[0]},
         "per_fold_pr_auc": [x["pr_auc"] for x in rows], "per_fold_roc_auc": [x["roc_auc"] for x in rows],
         "type_recall_at_5pct": {t: (float(hits[j] / n[j]) if n[j] else None) for j, t in enumerate(E.TYPES)}, "type_n": {t: int(n[j]) for j, t in enumerate(E.TYPES)}}
    with open(path, "a") as fh: fh.write(json.dumps(r) + "\n")
    print(model, fs, f"PR-AUC {r['pr_auc_mean']:.4f}", f"{r['seconds']}s", flush=True)
    return r

def main():
    model = sys.argv[1]; folds = set(range(15))
    args = sys.argv[2:]
    if args and args[0][0].isdigit():
        lo, _, hi = args[0].partition("-"); folds = set(range(int(lo), int(hi or lo) + 1)); args = args[1:]
    sets = args or list(F.FEATURE_SETS)
    if model == "rrcf": params = RRCF_SCREEN
    elif model == "lof": params = {"n_neighbors": 50, "scaler": "standard"}
    elif model == "ocsvm": params = {"nu": 0.05, "gamma": "scale", "kernel": "rbf", "scaler": "standard"}
    else: params = stage4_params(model)
    for fs in sets: evaluate(model, params, fs, folds, "feature-set screen (Stage 4 hyper-parameters held fixed)")

if __name__ == "__main__":
    main()
