"""Stage 6 Phase 2, XAI for Random Forest (audit + improvement of the existing SHAP analysis).
Audit of the existing Stage 2-5 SHAP code (src/failure_model_rf.py::explain_with_shap): correct (TreeExplainer, failure class, probability units, additivity checked) but
(1) computed on the locked rows, which Stage 6 must not read, (2) averaged over all rows so ~97% normal rows dominate, (3) no failure-type split, (4) no per-row reasons,
(5) no stability check, (6) no comparison with other importance measures, (7) no check of the correlated-feature problem. This module repeats the analysis on DEV rows only
(out-of-fold: each DEV row is explained by a forest that never saw it) and adds those missing pieces. The existing outputs/ files are not touched or reused.
Interpretation limits: SHAP describes what the MODEL uses, not what causes failures. Usage: python -m stage6.xai_rf"""
import warnings, logging
import numpy as np, pandas as pd
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, make_scorer
from stage6 import engine6 as E, nested_scores as N
from src import failure_model_rf as RF

logging.getLogger("shap").setLevel(logging.ERROR)
OUT = E.RESULTS / "phase2"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = ["RotSpeed", "ToolWear", "TempDiff", "Power", "Strain"]
# Documented AI4I failure rules -> model inputs that carry the rule (RNF is random by construction: no input should be systematically responsible)
DEFINING = {"HDF": {"TempDiff", "RotSpeed"}, "PWF": {"Power", "RotSpeed"}, "OSF": {"Strain", "ToolWear"}, "TWF": {"ToolWear"}}

def _fit(Xtr, ytr, seed=None):
    fs, params = E.config("rf"); p = dict(params)
    if seed is not None: p["random_state"] = seed
    return RF._new_forest(p).fit(Xtr, ytr)

def run():
    import shap
    fs, params = E.config("rf"); assert fs == "F8_derived_only"; X = E.X_for(fs); y = E.y_dev(); dev = E.dev(); fl = E.type_flags(); types = E.TYPES
    mt = E.machine_type().to_numpy(); nested = N.load("rf"); rows, rng = [], np.random.default_rng(7)
    per_fold_fail, interv_rows, perm_rows, imp_rows, add_err = [], [], [], [], []
    for k, rep, tr, te in E.outer_folds(5):
        rf = _fit(X[tr], y[tr]); proba = rf.predict_proba(X[te])[:, 1]
        assert np.allclose(proba, nested[k]["te_score"], atol=1e-9), "forest does not reproduce the Phase 1 cached score"
        ex = shap.TreeExplainer(rf); raw = ex.shap_values(X[te]); v = raw[:, :, 1] if raw.ndim == 3 else raw[1]; base = float(np.atleast_1d(ex.expected_value)[-1])
        err = float(np.max(np.abs(v.sum(1) + base - proba))); add_err.append(err); assert err < 1e-6, f"additivity error {err}"
        d = pd.DataFrame(v, columns=[f"shap_{f}" for f in FEATS]); d.insert(0, "fold", k); d.insert(0, "row_index", dev.index[te]); d["base_value"] = base; d["proba"] = proba; d["y"] = y[te]; d["Type"] = mt[te]
        for t in types: d[t] = fl.to_numpy()[te][:, types.index(t)]
        for j, f in enumerate(FEATS): d[f"val_{f}"] = X[te][:, j]
        rows.append(d)
        per_fold_fail.append(np.abs(v[y[te] == 1]).mean(0)); imp_rows.append(rf.feature_importances_)
        # interventional (background-data) SHAP on failures + 150 normals: sensitivity of the answer to the correlated-feature treatment
        sel = np.r_[np.flatnonzero(y[te] == 1), rng.choice(np.flatnonzero(y[te] == 0), 150, replace=False)]; bg = X[tr][rng.choice(len(tr), 200, replace=False)]
        ei = shap.TreeExplainer(rf, data=bg, feature_perturbation="interventional"); vi = ei.shap_values(X[te][sel], check_additivity=False); vi = vi[:, :, 1] if vi.ndim == 3 else vi[1]
        for j, f in enumerate(FEATS): interv_rows.append({"fold": k, "feature": f, "mean_abs_path_dependent": float(np.abs(v[sel, j]).mean()), "mean_abs_interventional": float(np.abs(vi[:, j]).mean())})
        agree = float((np.argmax(np.abs(v[sel]), 1) == np.argmax(np.abs(vi), 1)).mean())
        for r in interv_rows[-len(FEATS):]: r["top1_agree_rows"] = agree           # same value for every feature of this fold (row-level top-1 agreement)
        pi = permutation_importance(rf, X[te], y[te], scoring=make_scorer(average_precision_score, response_method="predict_proba"), n_repeats=5, random_state=11, n_jobs=1)
        for j, f in enumerate(FEATS): perm_rows.append({"fold": k, "feature": f, "perm_importance_pr_auc_drop": float(pi.importances_mean[j])})
    S = pd.concat(rows, ignore_index=True); S.to_csv(OUT / "xai_rf_shap_oof.csv", index=False)
    sh = S[[f"shap_{f}" for f in FEATS]].to_numpy(); ab = np.abs(sh); tab = pd.DataFrame({"feature": FEATS})
    tab["mean_abs_shap_all_rows"] = ab.mean(0); tab["mean_abs_shap_failures"] = ab[S.y == 1].mean(0); tab["mean_abs_shap_normal"] = ab[S.y == 0].mean(0)
    for t in types: tab[f"mean_abs_shap_{t}"] = ab[S[t].to_numpy() == 1].mean(0) if (S[t] == 1).any() else np.nan
    tab["n_failure_rows"] = int((S.y == 1).sum())
    tab["impurity_importance_mean_over_folds"] = np.mean(imp_rows, 0); tab = tab.merge(pd.DataFrame(perm_rows).groupby("feature", as_index=False).mean(numeric_only=True)[["feature", "perm_importance_pr_auc_drop"]], on="feature")
    tab["rank_shap_failures"] = tab.mean_abs_shap_failures.rank(ascending=False).astype(int); tab["rank_impurity"] = tab.impurity_importance_mean_over_folds.rank(ascending=False).astype(int)
    tab["rank_permutation"] = tab.perm_importance_pr_auc_drop.rank(ascending=False).astype(int); tab.to_csv(OUT / "xai_rf_importance.csv", index=False)
    # fraction of the failure-row |SHAP| mass carried by each feature, per failure type (same as above, normalised)
    # agreement with the documented rules
    ag = []
    for t, dset in DEFINING.items():
        m = S[t] == 1; top = np.array(FEATS)[np.argmax(ab[m.to_numpy()], 1)]; hit = float(np.mean([f in dset for f in top]))
        ag.append({"failure_type": t, "n": int(m.sum()), "defining_inputs": "+".join(sorted(dset)), "top1_is_defining_input": hit, "chance_level": len(dset) / len(FEATS),
                   "top1_distribution": "; ".join(f"{a}:{(top == a).mean():.2f}" for a in FEATS)})
    m = S["RNF"] == 1; top = np.array(FEATS)[np.argmax(ab[m.to_numpy()], 1)]; ag.append({"failure_type": "RNF (random by construction)", "n": int(m.sum()), "defining_inputs": "none", "top1_is_defining_input": np.nan, "chance_level": np.nan,
                                                                                     "top1_distribution": "; ".join(f"{a}:{(top == a).mean():.2f}" for a in FEATS)})
    pd.DataFrame(ag).to_csv(OUT / "xai_rf_rule_agreement.csv", index=False)
    # stability: across folds (Kendall tau of failure-row mean|SHAP| rankings) and across forest seeds (fold 0)
    taus = [stats.kendalltau(per_fold_fail[a], per_fold_fail[b])[0] for a in range(5) for b in range(a + 1, 5)]
    k, rep, tr, te = E.outer_folds(5)[0]; seeds = {}
    for sd in (0, 1, 2, 42):
        rf = _fit(X[tr], y[tr], sd); r = shap.TreeExplainer(rf).shap_values(X[te][y[te] == 1]); r = r[:, :, 1] if r.ndim == 3 else r[1]; seeds[sd] = np.abs(r).mean(0)
    st = [stats.kendalltau(seeds[a], seeds[b])[0] for a in seeds for b in seeds if a < b]
    pd.DataFrame([{"check": "across-fold agreement of failure-row mean|SHAP| ranking (Kendall tau, mean of 10 fold pairs)", "value": float(np.mean(taus)), "min": float(np.min(taus))},
                  {"check": "across-forest-seed agreement on fold 0 (Kendall tau, mean of 6 seed pairs)", "value": float(np.mean(st)), "min": float(np.min(st))},
                  {"check": "max additivity error |base + sum(SHAP) - probability| over folds", "value": float(max(add_err)), "min": np.nan}]).to_csv(OUT / "xai_rf_stability.csv", index=False)
    pd.DataFrame(interv_rows).drop(columns="fold").groupby("feature", as_index=False).mean(numeric_only=True).to_csv(OUT / "xai_rf_path_vs_interventional.csv", index=False)
    d8 = dev[E.ORIGINAL].copy(); from src import features as Fe; Xn = Fe.build(d8[y == 0], fs); Xn.corr(method="spearman").to_csv(OUT / "xai_feature_correlation.csv")
    pd.set_option("display.width", 240); print(tab.round(4).to_string(index=False)); print(pd.DataFrame(ag).round(3).to_string(index=False)); print(pd.read_csv(OUT / "xai_rf_stability.csv").to_string(index=False))
    print(pd.read_csv(OUT / "xai_rf_path_vs_interventional.csv").round(4).to_string(index=False)); print(Xn.corr(method="spearman").round(2))

if __name__ == "__main__": run()
