"""NASA Milling external experiment (tool wear), separate from AI4I. Question: how well do the four PulseForge MODEL TYPES (IF, EIF, RRCF as healthy-only detectors; RF supervised)
adapt to real vibration / acoustic-emission / spindle-current features of a milling tool, when asked to flag runs with flank wear VB >= 0.3 mm (sensitivity 0.2 and 0.4)?
The model CODE is reused (src/anomaly_model_*.py, src/failure_model_rf.py); the parameters below are NASA-specific, declared in advance, and NOT the AI4I Stage 5 configurations.
No tuning was done. Nothing here is compared with, or claimed to validate, AI4I results. No remaining-useful-life or deployment claim.
Protocol (leave-one-case-out, 16 outer folds):
  * a held-out case contributes NOTHING to fitting, scaling, thresholds or selection (assert_case_disjoint on every fit);
  * IF/EIF/RRCF are fitted on HEALTHY runs (VB < 0.15 mm) of the training cases only and scaled with statistics of those runs only; RF is fitted on all labelled training runs;
  * the decision threshold (max F1) is chosen on inner leave-one-case-out scores of the training cases, never on the held-out case;
  * baselines: prevalence (no information), run order within the case, operating conditions (depth of cut, feed, material).
Metrics are pooled over held-out cases; confidence intervals come from a CASE-level bootstrap (resampling whole cases), because runs of one case are not independent.
Usage: python -m stage6.phase3.nasa.experiments"""
from __future__ import annotations
import json, platform
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from stage6 import thresholds as T                                  # generic threshold/metric helpers (choose, metrics); no AI4I data is touched by calling them
from stage6.phase3.nasa import data as D, features as FE, labels as L, splits as S

RES = D.RES; CACHE = D.ROOT / "stage6" / "cache" / "phase3" / "nasa"; SEED = 42
CONFIG = {
    "if": {"n_estimators": 300, "max_samples": "auto", "contamination": "auto", "max_features": 1.0, "bootstrap": False, "random_state": SEED, "scaler": "standard"},
    "eif": {"ntrees": 300, "sample_size": 32, "ndim": 2, "ntry": 1, "coefs": "uniform", "prob_pick_avg_gain": 0.0, "prob_pick_pooled_gain": 0, "scoring_metric": "depth", "random_seed": SEED, "scaler": "standard"},
    "rrcf": {"num_trees": 100, "tree_size": 32, "random_state": SEED, "measure": "disp", "aggregation": "mean_log", "scaler": "standard"},
    "rf": {"n_estimators": 500, "min_samples_leaf": 2, "class_weight": "balanced", "random_state": SEED},
}
UNSUPERVISED = ("if", "eif", "rrcf"); BASELINES = ("prevalence", "run_order", "operating_conditions"); MIN_HEALTHY = 8

def default_scorer(model, params):
    from stage5 import scorers
    return scorers.get_scorer(model, params)

def _params(model, n_healthy):
    p = dict(CONFIG[model])
    if model == "rrcf": p["tree_size"] = int(min(p["tree_size"], n_healthy))
    if model == "eif": p["sample_size"] = int(min(p["sample_size"], n_healthy))
    return p

def fit_score(model, X, aux, case, yw, healthy, fit_idx, query_idx, held_out, scorer_factory=default_scorer):
    """Score `query_idx` with a model fitted on `fit_idx` only. Returns scores (higher = more worn-like)."""
    S.assert_case_disjoint(case, fit_idx, held_out)
    if model in UNSUPERVISED:
        h = fit_idx[healthy[fit_idx]]
        if len(h) < MIN_HEALTHY: return np.full(len(query_idx), np.nan)
        S.assert_case_disjoint(case, h, held_out); return scorer_factory(model, _params(model, len(h)))(X[h], np.zeros(len(h), int), X[query_idx])
    if model == "rf":
        y = yw[fit_idx].astype(int)
        if y.min() == y.max(): return np.full(len(query_idx), np.nan)
        return scorer_factory("rf", _params("rf", 0))(X[fit_idx], y, X[query_idx])
    cols = {"prevalence": None, "run_order": ["order_in_case"], "operating_conditions": ["DOC", "feed", "material"]}[model]
    if cols is None: return np.full(len(query_idx), float(yw[fit_idx].mean()))
    y = yw[fit_idx].astype(int)
    if y.min() == y.max(): return np.full(len(query_idx), np.nan)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(aux.iloc[fit_idx][cols], y).predict_proba(aux.iloc[query_idx][cols])[:, 1]

def run_threshold(X, aux, thr_mm, models, scorer_factory=default_scorer):
    case = aux.case.to_numpy(); yw = L.worn(aux, thr_mm); healthy = L.healthy(aux); use = L.usable(aux); rows = []
    for c, tr, te in S.loco(case, use):
        for m in models:
            inner = np.full(len(case), np.nan)
            for c2, tr2, te2 in S.inner_loco(case, tr): inner[te2] = fit_score(m, X, aux, case, yw, healthy, tr2, te2, {c, c2}, scorer_factory)
            ok = ~np.isnan(inner[tr]); yt = yw[tr].astype(int)
            thr = T.choose("max_f1", yt[ok], inner[tr][ok]) if ok.sum() > 5 and len(set(yt[ok])) == 2 else np.nan
            s = fit_score(m, X, aux, case, yw, healthy, tr, te, {c}, scorer_factory)
            for i, v in zip(te, s): rows.append({"threshold_mm": thr_mm, "model": m, "case": c, "run_index": int(i), "material": int(aux.material.iloc[i]), "VB": float(aux.VB.iloc[i]), "worn": int(yw[i]), "score": float(v), "decision_threshold": thr})
    return pd.DataFrame(rows)

def case_bootstrap(df, B=2000, seed=0):
    cases = df.case.unique(); rng = np.random.default_rng(seed); groups = {c: g for c, g in df.groupby("case")}; ap, roc = [], []
    for _ in range(B):
        g = pd.concat([groups[c] for c in rng.choice(cases, len(cases), replace=True)])
        if g.worn.nunique() < 2: continue
        ap.append(average_precision_score(g.worn, g.score)); roc.append(roc_auc_score(g.worn, g.score))
    return np.percentile(ap, [2.5, 97.5]), np.percentile(roc, [2.5, 97.5])

def summarize(R: pd.DataFrame):
    out = []
    for (thr, m), g in R.groupby(["threshold_mm", "model"]):
        g = g.dropna(subset=["score"]); 
        if g.worn.nunique() < 2: continue
        ci_ap, ci_roc = case_bootstrap(g); pred = (g.score >= g.decision_threshold) if g.decision_threshold.notna().all() else None
        mt = T.metrics(g.worn.to_numpy(), pred.to_numpy()) if pred is not None else {}
        out.append({"threshold_mm": thr, "model": m, "runs": len(g), "cases": g.case.nunique(), "worn_runs": int(g.worn.sum()), "prevalence": float(g.worn.mean()), "pr_auc": average_precision_score(g.worn, g.score), "pr_auc_ci_lo": ci_ap[0], "pr_auc_ci_hi": ci_ap[1],
                    "roc_auc": roc_auc_score(g.worn, g.score), "roc_auc_ci_lo": ci_roc[0], "roc_auc_ci_hi": ci_roc[1], **{k: mt.get(k) for k in ("precision", "recall", "f1", "fp", "fn")},
                    **{f"pr_auc_material_{mat}": (average_precision_score(h.worn, h.score) if h.worn.nunique() == 2 else np.nan) for mat, h in g.groupby("material")}})
    return pd.DataFrame(out)

def run(models=None, thresholds=None, scorer_factory=default_scorer, save=True):
    meta, sig = D.load(); X = FE.build(sig, D.CHANNELS).to_numpy(); aux = meta.reset_index(drop=True); models = models or (list(UNSUPERVISED) + ["rf"] + list(BASELINES)); thresholds = thresholds or [L.WORN_MM, *L.SENSITIVITY_MM]
    R = pd.concat([run_threshold(X, aux, t, models, scorer_factory) for t in thresholds], ignore_index=True); M = summarize(R)
    if save:
        RES.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True); R.to_csv(CACHE / "nasa_run_scores.csv", index=False); M.to_csv(RES / "nasa_main_results.csv", index=False); L.summary(meta).to_csv(RES / "nasa_case_summary.csv", index=False)
        import sklearn, scipy
        cfg = {"configs": CONFIG, "seed": SEED, "worn_mm": L.WORN_MM, "sensitivity_mm": list(L.SENSITIVITY_MM), "healthy_mm": L.HEALTHY_MM, "n_features": int(X.shape[1]), "features_per_channel": FE.NAMES, "channels": D.CHANNELS,
               "zip_sha256": (D.DATA / "mill_zip.sha256").read_text().split()[0] if (D.DATA / "mill_zip.sha256").exists() else None, "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "scipy": scipy.__version__}}
        (RES / "nasa_config.json").write_text(json.dumps(cfg, indent=1))
    pd.set_option("display.width", 250); print(M.round(3).to_string(index=False)); return R, M

if __name__ == "__main__": run()
