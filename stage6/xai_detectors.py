"""Stage 6 Phase 2, XAI for the three anomaly detectors (IF, EIF, RRCF).  DEV rows only; models and Stage 5 configurations unchanged.

Method: OCCLUSION SENSITIVITY (a model-agnostic, perturbation-based measure).
  For a row x and a sensor s: sensitivity_s(x) = score(x) - mean over K reference rows r of score(x with sensor s replaced by r's value),
  where the reference rows are random NORMAL training rows of the same fold. Positive = the row's own value of that sensor makes it look MORE anomalous
  than a typical normal value would. For the RAW-SENSOR version the derived features (TempDiff, Power, Strain) are recomputed after the replacement, so the
  replaced row stays physically consistent. A MODEL-INPUT version (IF, EIF only) replaces one model-input column and leaves the others untouched.
  IMPORTANT (user requirement): these numbers are SENSITIVITIES, not an additive decomposition. They do NOT sum to the anomaly score, the sum of
  them has no meaning, scores are in each model's own units (not comparable across models), and the "share" columns are only a ranking aid.
  Sensitivities describe what the MODEL reacts to, not causes of failure.
Rows explained: every failure row of the outer-test part plus 60 random normal rows per fold (seeded), each explained by the model that never saw it.
Also here: a verification of TreeSHAP for scikit-learn IsolationForest (see `treeshap_check`).
Usage: python -m stage6.xai_detectors MODEL   |   python -m stage6.xai_detectors treeshap   |   python -m stage6.xai_detectors summarize"""
import sys, json, time, logging
import numpy as np, pandas as pd
from scipy import stats
from stage5 import scorers
from stage6 import engine6 as E, nested_scores as N
from src import features as F

OUT = E.RESULTS / "phase2"; CACHE = E.CACHE / "phase2"; OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
SENS = F.ORIGINAL; K_REF = {"if": 10, "eif": 10, "rrcf": 5}; N_NORMAL = 60
# documented AI4I failure rules -> RAW sensors that define them (RNF and the random part of TWF are not rule-based)
DEFINING = {"HDF": {"AirTemp", "ProcessTemp", "RotSpeed"}, "PWF": {"Torque", "RotSpeed"}, "OSF": {"ToolWear", "Torque"}, "TWF": {"ToolWear"}}
GROUPS = ["Temps(Air+Process)", "RotSpeed", "Torque", "ToolWear"]                 # primary reporting level: temperature sensors are occluded JOINTLY
DEFINING_G = {"HDF": {"Temps(Air+Process)", "RotSpeed"}, "PWF": {"Torque", "RotSpeed"}, "OSF": {"ToolWear", "Torque"}, "TWF": {"ToolWear"}}
def path(model, k): return CACHE / f"occ2_{model}_f{k}.npz"

def run(model: str, ref_seed: int = 5, tag: str = "", folds=range(5)):
    fs, params = E.config(model); X = E.X_for(fs); y = E.y_dev(); dev = E.dev(); raw = dev[SENS].reset_index(drop=True); sc = scorers.get_scorer(model, params)
    K = K_REF[model]; cols = F.FEATURE_SETS[fs]; outer = {k: (tr, te) for k, _, tr, te in E.outer_folds(5)}
    for k in folds:
        f = path(model, k) if not tag else CACHE / f"occ2_{model}{tag}_f{k}.npz"
        if f.exists(): continue
        t0 = time.time(); tr, te = outer[k]; rng = np.random.default_rng(100 * ref_seed + k); fail = te[y[te] == 1]; norm = rng.choice(te[y[te] == 0], N_NORMAL, replace=False)
        rows = np.r_[fail, norm]; refs = rng.choice(tr[y[tr] == 0], K, replace=False); R = raw.iloc[rows].reset_index(drop=True); Rf = raw.iloc[refs].reset_index(drop=True); n = len(rows)
        blocks = [X[rows]]
        for s in SENS:                                      # raw-sensor occlusion: replace the sensor, recompute derived features
            for r in range(K):
                c = R.copy(); c[s] = Rf.loc[r, s]; blocks.append(F.build(c, fs).to_numpy())
        for r in range(K):                                  # joint occlusion of the two temperature sensors (they are strongly correlated; replacing one alone makes an unrealistic TempDiff)
            c = R.copy(); c["AirTemp"] = Rf.loc[r, "AirTemp"]; c["ProcessTemp"] = Rf.loc[r, "ProcessTemp"]; blocks.append(F.build(c, fs).to_numpy())
        inp = model in ("if", "eif")
        if inp:                                              # model-input occlusion (one model-input column replaced, others untouched)
            Xr = X[refs]
            for j in range(len(cols)):
                for r in range(K):
                    b = X[rows].copy(); b[:, j] = Xr[r, j]; blocks.append(b)
        blocks.append(X[rows])                               # repeat of the original rows at the END: measures scoring noise (RRCF's probe insertion uses the tree's random stream, so a row's score depends on its position in the query)
        sco = sc(X[tr], y[tr], np.vstack(blocks)).reshape(len(blocks), n); s_dup = sco[-1]; sco = sco[:-1]
        s0 = sco[0]; sens = np.stack([s0 - sco[1 + i * K: 1 + (i + 1) * K].mean(0) for i in range(len(SENS))], 1)
        o = 1 + len(SENS) * K; sens_temps = s0 - sco[o: o + K].mean(0); o += K
        sens_in = np.stack([s0 - sco[o + j * K: o + (j + 1) * K].mean(0) for j in range(len(cols))], 1) if inp else np.zeros((n, 0))
        sens_group = np.column_stack([sens_temps, sens[:, SENS.index("RotSpeed")], sens[:, SENS.index("Torque")], sens[:, SENS.index("ToolWear")]])
        nested = N.load(model)[k]; pos = {r: i for i, r in enumerate(nested["te_idx"])}; chk = np.max(np.abs(s0 - nested["te_score"][[pos[r] for r in rows]]))
        if model == "rrcf":      # not bit-identical because of the position-dependent random stream; require a high rank agreement instead (RRCF re-scoring of the same rows gives Spearman about 0.83 on all rows, see rrcf_scoring_repeatability.csv)
            rho = stats.spearmanr(s0, nested["te_score"][[pos[r] for r in rows]])[0]; assert rho > 0.9, f"rrcf: explained-row scores disagree with Phase 1 cache (rho={rho})"
        else: assert chk < 1e-6 * max(1, np.abs(s0).max()), f"{model}: explained-row scores differ from Phase 1 cache ({chk})"
        np.savez_compressed(f, rows=rows, y=y[rows], score=s0, sens=sens, sens_group=sens_group, sens_in=sens_in, cols=np.array(cols), K=K, refs=refs, max_diff=chk, dup_sd=float(np.std(s0 - s_dup)), score_sd=float(np.std(s0)))
        print(model, "fold", k, f"{time.time() - t0:.0f}s rows={n} scored={sco.size}", flush=True)

def _load(model, tag=""):
    out = []
    for k in range(5):
        f = CACHE / (f"occ2_{model}{tag}_f{k}.npz" if tag else f"occ2_{model}_f{k}.npz")
        if f.exists(): out.append((k, np.load(f)))
    return out

# ------------------------------------------------------------------ TreeSHAP verification for scikit-learn IsolationForest
def treeshap_check():
    import shap
    from sklearn.ensemble import IsolationForest
    from sklearn.ensemble._iforest import _average_path_length
    from src.common import scale_on_normal
    fs, params = E.config("if"); X = E.X_for(fs); y = E.y_dev(); k, rep, tr, te = E.outer_folds(5)[0]; p = dict(params); scaler = p.pop("scaler", "standard")
    Xn, Xq = scale_on_normal(X[tr][y[tr] == 0], X[te], kind=scaler); m = IsolationForest(**p, n_jobs=1).fit(Xn); Xq = Xq[:300]
    # (1) the model's own anomaly score and its path-length ingredients, recomputed by hand from the trees
    depths = np.zeros(len(Xq))
    for t, feats in zip(m.estimators_, m.estimators_features_):
        leaf = t.apply(Xq[:, feats]); depths += np.asarray(t.decision_path(Xq[:, feats]).sum(1)).ravel() + _average_path_length(t.tree_.n_node_samples[leaf]) - 1.0
    mean_depth = depths / len(m.estimators_); score_by_hand = 2 ** (-mean_depth / _average_path_length([m.max_samples_])); hand_err = float(np.max(np.abs(-score_by_hand - m.score_samples(Xq))))
    # (2) what TreeSHAP explains
    ex = shap.TreeExplainer(m); v = ex.shap_values(Xq); base = float(np.atleast_1d(ex.expected_value)[0]); tot = v.sum(1) + base
    out = {"n_rows": len(Xq), "hand_computed_score_matches_score_samples_max_err": hand_err,
           "treeshap_base_plus_sum_vs_mean_path_length_max_err": float(np.max(np.abs(tot - mean_depth))),
           "treeshap_base_plus_sum_vs_anomaly_score_max_err": float(np.max(np.abs(tot - (-m.score_samples(Xq))))),
           "treeshap_base_plus_sum_vs_score_samples_max_err": float(np.max(np.abs(tot - m.score_samples(Xq)))), "base_value": base,
           "anomaly_score_is_nonlinear_in_depth": True}
    # additivity on the SCORE scale: would need score = base_score + sum(phi_score). Applying 2^(-x/c) to (base + sum) reproduces the score, but the per-feature pieces of a nonlinear transform are not additive
    c = _average_path_length([m.max_samples_]); out["score_from_transformed_total_max_err"] = float(np.max(np.abs(2 ** (-tot / c) - score_by_hand)))
    out["verdict"] = ("TreeSHAP values add up exactly on the mean-path-length (depth) scale, but NOT on the anomaly-score scale: the anomaly score is the non-linear transform 2^(-depth/c), "
                      "so per-feature values in score units are not additive. Under the approved rule (additivity must be verified on the anomaly-score scale) TreeSHAP is NOT used as an explanation "
                      "of the IF anomaly score. It is reported only as a labelled depth-scale diagnostic cross-check against occlusion.")
    (OUT / "xai_if_treeshap_verification.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
    # diagnostic cross-check against MODEL-INPUT occlusion (same units caveat: depth vs score are different scales; compare direction and ranking only)
    rows_all = []
    for k2, z in _load("if"):
        pass
    return out

def treeshap_vs_occlusion():
    """Diagnostic only: per failure row, rank agreement between -TreeSHAP(depth) and input-level occlusion sensitivity (fold 0 forest, rows of fold 0 explained)."""
    import shap
    from sklearn.ensemble import IsolationForest
    from src.common import scale_on_normal
    fs, params = E.config("if"); X = E.X_for(fs); y = E.y_dev(); z = dict(_load("if"))[0]; k, rep, tr, te = E.outer_folds(5)[0]; p = dict(params); scaler = p.pop("scaler", "standard")
    Xn, Xq = scale_on_normal(X[tr][y[tr] == 0], X[z["rows"]], kind=scaler); m = IsolationForest(**p, n_jobs=1).fit(Xn); v = -shap.TreeExplainer(m).shap_values(Xq)   # minus: shorter path = more anomalous
    occ = z["sens_in"]; fail = z["y"] == 1; rho = [stats.spearmanr(v[i], occ[i])[0] for i in np.flatnonzero(fail)]
    res = {"failure_rows": int(fail.sum()), "mean_per_row_spearman_between_features": float(np.nanmean(rho)), "median": float(np.nanmedian(rho)),
           "top1_feature_agreement": float((v[fail].argmax(1) == occ[fail].argmax(1)).mean())}
    (OUT / "xai_if_treeshap_vs_occlusion.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return res

def summarize():
    rows, rule = [], []; allrows = []
    fl = E.type_flags(); dev_index = E.dev().index; types = E.TYPES; fl_np = fl.to_numpy(); mt = E.machine_type().to_numpy()
    for model in ("if", "eif", "rrcf"):
        L = _load(model)
        if not L: continue
        for k, z in L:
            sens = z["sens"]; sg = z["sens_group"]; tot = np.abs(sens).sum(1, keepdims=True); share = np.abs(sens) / np.maximum(tot, 1e-12)
            for i, r in enumerate(z["rows"]):
                allrows.append({"model": model, "fold": k, "row_index": int(dev_index[r]), "y": int(z["y"][i]), "score": float(z["score"][i]), "Type": mt[r],
                                **{t: int(fl_np[r, j]) for j, t in enumerate(types)}, **{f"sens_{s}": float(sens[i, j]) for j, s in enumerate(SENS)}, **{f"gsens_{s}": float(sg[i, j]) for j, s in enumerate(GROUPS)}, **{f"rank_share_{s}": float(share[i, j]) for j, s in enumerate(SENS)}})
    A = pd.DataFrame(allrows); A.to_csv(OUT / "xai_detectors_row_sensitivity.csv", index=False)
    for model, g in A.groupby("model"):
        for grp, gg in [("failures", g[g.y == 1]), ("normal", g[g.y == 0])] + [(t, g[g[t] == 1]) for t in types]:
            if len(gg) == 0: continue
            rows.append({"model": model, "group": grp, "n": len(gg), **{f"mean_sens_{s}": gg[f"sens_{s}"].mean() for s in SENS}, **{f"mean_abs_sens_{s}": gg[f"sens_{s}"].abs().mean() for s in SENS}, **{f"mean_gsens_{s}": gg[f"gsens_{s}"].mean() for s in GROUPS}})
        S = np.array([[r[f"sens_{s}"] for s in SENS] for r in g.to_dict("records")]); tot_ranks = None
        for t, dset in DEFINING_G.items():
            gg = g[g[t] == 1]
            if len(gg) == 0: continue
            top = np.array(GROUPS)[gg[[f"gsens_{s}" for s in GROUPS]].to_numpy().argmax(1)]
            rule.append({"model": model, "failure_type": t, "n": len(gg), "defining_sensor_groups": "+".join(sorted(dset)), "top1_group_is_defining": float(np.mean([a in dset for a in top])), "chance_level": len(dset) / len(GROUPS)})
            top1 = np.array(SENS)[gg[[f"sens_{s}" for s in SENS]].to_numpy().argmax(1)]; rule[-1]["top1_single_sensor_is_defining(uncorrected, for comparison)"] = float(np.mean([a in DEFINING[t] for a in top1]))
        gg = g[g["RNF"] == 1]
        if len(gg): rule.append({"model": model, "failure_type": "RNF (random by construction)", "n": len(gg), "defining_sensor_groups": "none"})
    pd.DataFrame(rows).to_csv(OUT / "xai_detectors_sensitivity_summary.csv", index=False); R = pd.DataFrame(rule); R.to_csv(OUT / "xai_detectors_rule_agreement.csv", index=False)
    # stability against the choice of reference rows (IF/EIF re-run on fold 0 with another reference seed)
    st = []
    for model in ("if", "eif"):
        a = dict(_load(model)).get(0); b = dict(_load(model, "_refseed6")).get(0)
        if a is not None and b is not None:
            st.append({"model": model, "check": "Spearman between group sensitivities (all explained rows x 4 groups), reference seed 5 vs 6, fold 0", "value": float(stats.spearmanr(a["sens_group"].ravel(), b["sens_group"].ravel())[0]),
                       "top1_group_agreement": float((a["sens_group"].argmax(1) == b["sens_group"].argmax(1)).mean())})
    pd.DataFrame(st).to_csv(OUT / "xai_detectors_stability.csv", index=False)
    nz = []
    for model in ("if", "eif", "rrcf"):
        for k, z in _load(model):
            sg = z["sens_group"]; nz.append({"model": model, "fold": k, "sd_of_repeat_score_difference": float(z["dup_sd"]), "sd_of_scores": float(z["score_sd"]), "mean_abs_group_sensitivity": float(np.abs(sg).mean())})
    pd.DataFrame(nz).to_csv(OUT / "xai_detectors_scoring_noise.csv", index=False)
    # agreement between detectors on the same failure rows
    if A.model.nunique() > 1:
        ag = []
        for a, b in [("if", "eif"), ("if", "rrcf"), ("eif", "rrcf")]:
            if a in A.model.unique() and b in A.model.unique():
                idx = sorted(set(A[(A.model == a) & (A.y == 1)].row_index) & set(A[(A.model == b) & (A.y == 1)].row_index))
                Sa = A[(A.model == a) & A.row_index.isin(idx)].sort_values("row_index")[[f"gsens_{s}" for s in GROUPS]].to_numpy(); Sb = A[(A.model == b) & A.row_index.isin(idx)].sort_values("row_index")[[f"gsens_{s}" for s in GROUPS]].to_numpy()
                ag.append({"pair": f"{a} vs {b}", "failure_rows": len(idx), "top1_sensor_agreement": float((Sa.argmax(1) == Sb.argmax(1)).mean()), "mean_per_row_spearman": float(np.nanmean([stats.spearmanr(Sa[i], Sb[i])[0] for i in range(len(idx))]))})
        pd.DataFrame(ag).to_csv(OUT / "xai_detectors_agreement.csv", index=False)
    pd.set_option("display.width", 250); print(pd.DataFrame(rows)[["model", "group", "n"] + [f"mean_gsens_{s}" for s in GROUPS]].round(4).to_string(index=False)); print(R.round(3).to_string(index=False)); print(pd.DataFrame(st).round(3).to_string(index=False))
    if A.model.nunique() > 1: print(pd.DataFrame(ag).round(3).to_string(index=False))

if __name__ == "__main__":
    logging.getLogger("shap").setLevel(logging.ERROR); a = sys.argv[1]
    if a == "treeshap": treeshap_check(); treeshap_vs_occlusion()
    elif a == "summarize": summarize()
    elif a == "refseed": run(sys.argv[2], ref_seed=6, tag="_refseed6", folds=[0])
    else: run(a)
