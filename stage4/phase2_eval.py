"""Phase 2: label inconsistencies - (a) same trained scores judged under alternative labels,
(b) models retrained under alternative labels, (c) where the models rank the inconsistent rows.
Writes stage4/results/phase2_*.csv. The dataset and the target column are never modified."""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from stage4 import engine, run_cv
from stage4.engine import FEATURES
from src.common import select_threshold_max_f1, binary_metrics

MODELS = ["if", "eif", "rrcf", "rf"]
NFOLD = {"if": 15, "eif": 15, "rf": 15, "rrcf": 5}   # RRCF retrained variants only on repeat 0 (cost)

def folds_cached(model, tag, n):
    d = run_cv.CACHE / f"{tag}_{model}"
    return [dict(np.load(d / f"fold{i:02d}.npz")) for i in range(n)]

def eval_fold(d, y_eval, keep, y_thr, keep_thr):
    """Metrics on the kept held-out rows under y_eval, threshold = max-F1 of inner OOF under (y_thr, keep_thr)."""
    tr, te = d["train_pos"], d["test_pos"]
    m_tr = keep_thr[tr] & np.isfinite(d["inner_oof"])
    thr = select_threshold_max_f1(y_thr[tr][m_tr], d["inner_oof"][m_tr])[0]
    m_te = keep[te]; s = d["test_score"][m_te]; yt = y_eval[te][m_te]
    mt = binary_metrics(yt, (s >= thr).astype(int), s)
    return {"pr_auc": mt["pr_auc"], "roc_auc": mt["roc_auc"], "precision": mt["precision"], "recall": mt["recall"],
            "f1": mt["f1"], "n_eval_rows": int(m_te.sum()), "n_eval_failures": int(yt.sum())}

def main():
    dev = engine.load_dev(); V = engine.label_variants(dev); y0, k0 = V["L0"]
    out_a, out_b = [], []
    for m in MODELS:
        base = run_cv.load(m, "baseline")
        for L, (yL, kL) in V.items():
            for i, d in enumerate(base):
                out_a.append({"model": m, "variant": L, "fold": i, **eval_fold(d, yL, kL, y0, k0)})
            if L == "L0": continue
            for i, d in enumerate(folds_cached(m, f"lab{L}", NFOLD[m])):
                out_b.append({"model": m, "variant": L, "fold": i, **eval_fold(d, yL, kL, yL, kL)})
    pd.DataFrame(out_a).to_csv(engine.RESULTS / "phase2_rescored_per_fold.csv", index=False)
    pd.DataFrame(out_b).to_csv(engine.RESULTS / "phase2_retrained_per_fold.csv", index=False)
    # baseline L0 on the same fold subsets as the retrained variants (RRCF: first 5 folds) for a fair comparison
    # (c) where do the models rank inconsistent rows? mean percentile rank (1 = most failure-like) over the 3 repeats
    f = engine.load_type_flags().loc[dev.index]; anyf = f.to_numpy().max(axis=1) == 1
    groups = {"normal rows (no flag)": (y0 == 0) & ~anyf, "failures explained by HDF/PWF/OSF": (y0 == 1) & (f[["HDF", "PWF", "OSF"]].max(axis=1) == 1).to_numpy(),
              "failures flagged only TWF": (y0 == 1) & (f["TWF"] == 1).to_numpy() & ~(f[["HDF", "PWF", "OSF", "RNF"]].max(axis=1) == 1).to_numpy(),
              "failures with NO type flag": (y0 == 1) & ~anyf,
              "RNF-flagged rows labelled normal": (f["RNF"] == 1).to_numpy() & (y0 == 0)}
    rows = []
    for m in MODELS:
        pct = np.zeros(len(dev)); cnt = np.zeros(len(dev))
        for d in run_cv.load(m, "baseline"):
            te = d["test_pos"]; r = pd.Series(d["test_score"]).rank(pct=True).to_numpy()
            pct[te] += r; cnt[te] += 1
        pct /= cnt
        for g, mask in groups.items():
            rows.append({"model": m, "group": g, "n_rows": int(mask.sum()), "mean_percentile_rank": float(pct[mask].mean())})
    pd.DataFrame(rows).to_csv(engine.RESULTS / "phase2_rank_of_inconsistent_rows.csv", index=False)

if __name__ == "__main__":
    main()
