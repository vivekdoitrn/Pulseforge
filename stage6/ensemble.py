"""Stage 6, Experiment 1: does combining the existing models help? (EXPERIMENTAL; the four models stay independent and are not changed.)

Objective: test majority voting, score averaging (soft voting), PR-AUC-weighted averaging and a learned (stacked) weighting against each model alone.
Data/protocol: DEV rows, 5 outer folds (first DEV repeat). For each outer fold every method is built ONLY from the outer-train rows' inner out-of-fold
scores (percentile normalisation, weights, thresholds) and evaluated on the outer-test rows (stage6/nested_scores.py). Pooled outer-test results.
Predeclared verdict: an ensemble is "supported" only if its PR-AUC gain over its reference model has a paired-bootstrap 95% interval above 0 with
Holm-adjusted p < 0.05 AND its F1 difference interval is not entirely below 0. Reference for detector-only ensembles = RRCF (best Stage 5 detector on DEV);
for all others = RF. Anything else is reported as "not supported". Ensemble outputs are written to stage6/results/phase1 only; no existing output is touched.
Usage: python -m stage6.ensemble"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from stage6 import engine6 as E, nested_scores as N, thresholds as T

MODELS = E.MODELS; IDX = {m: i for i, m in enumerate(MODELS)}; D3 = [0, 1, 2]; A4 = [0, 1, 2, 3]; B = 2000

def _pct(ref_normals, s):
    ref = np.sort(ref_normals); return np.searchsorted(ref, s, side="right") / len(ref)

def build_methods(f_by_model, y, k):
    """-> {name: (score_train, score_test, hard_threshold_or_None, group)}; everything uses outer-train information only."""
    ytr = y[f_by_model[MODELS[0]][k]["tr_idx"]]; tr = np.column_stack([f_by_model[m][k]["inner_oof"] for m in MODELS]); te = np.column_stack([f_by_model[m][k]["te_score"] for m in MODELS])
    Ptr = np.column_stack([_pct(tr[ytr == 0, j], tr[:, j]) for j in range(4)]); Pte = np.column_stack([_pct(tr[ytr == 0, j], te[:, j]) for j in range(4)])
    pr_auc_tr = np.array([average_precision_score(ytr, tr[:, j]) for j in range(4)]); M = {}
    for j, m in enumerate(MODELS): M[m.upper()] = (tr[:, j], te[:, j], None, "single")
    best_det = int(np.argmax(pr_auc_tr[:3]))
    sets = {"D3": D3, "A4": A4, "RF+best": [3, best_det]}
    for nm, cols in sets.items(): M[f"soft_mean[{nm}]"] = (Ptr[:, cols].mean(1), Pte[:, cols].mean(1), None, "soft")
    for nm, cols in (("D3", D3), ("A4", A4)):
        w = pr_auc_tr[cols] / pr_auc_tr[cols].sum(); M[f"weighted_prauc[{nm}]"] = (Ptr[:, cols] @ w, Pte[:, cols] @ w, None, "weighted")
        lr = LogisticRegression(C=1.0, max_iter=1000); cv = StratifiedKFold(5, shuffle=True, random_state=42)
        s_tr = cross_val_predict(lr, Ptr[:, cols], ytr, cv=cv, method="predict_proba")[:, 1]; lr.fit(Ptr[:, cols], ytr)
        M[f"stacked_LR[{nm}]"] = (s_tr, lr.predict_proba(Pte[:, cols])[:, 1], None, "stacked")
    thr = [T.choose("max_f1", ytr, tr[:, j]) for j in range(4)]          # each model's own Stage-5-style threshold
    vtr = np.column_stack([tr[:, j] >= thr[j] for j in range(4)]).astype(int); vte = np.column_stack([te[:, j] >= thr[j] for j in range(4)]).astype(int)
    for nm, cols, need in (("majority[D3]", D3, 2), ("any[A4]", A4, 1), ("2of4[A4]", A4, 2), ("majority[A4]", A4, 3), ("all[A4]", A4, 4)):
        M[nm] = (vtr[:, cols].sum(1).astype(float), vte[:, cols].sum(1).astype(float), float(need), "vote")
    return M, ytr, dict(zip(MODELS, thr)), pr_auc_tr

def run():
    y = E.y_dev(); data = {m: N.load(m) for m in MODELS}; names = None; per_method = {}; folds = []
    for k in range(5):
        M, ytr, thr_single, _ = build_methods(data, y, k); names = list(M); te_idx = data[MODELS[0]][k]["te_idx"]; yte = y[te_idx]
        for nm, (s_tr, s_te, hard, grp) in M.items():
            thr = hard if hard is not None else T.choose("max_f1", ytr, s_tr); pred = s_te >= thr; d = per_method.setdefault(nm, {"s": [], "p": [], "y": [], "i": [], "grp": grp, "pr": []})
            d["s"].append(s_te); d["p"].append(pred); d["y"].append(yte); d["i"].append(te_idx); d["pr"].append(average_precision_score(yte, s_te))
            folds.append({"method": nm, "fold": k, "pr_auc": d["pr"][-1], **T.metrics(yte, pred)})
    for nm, d in per_method.items():
        for key in ("s", "p", "y", "i"): d[key] = np.concatenate(d[key])
    order = np.argsort(per_method["RF"]["i"]); ref_i = per_method["RF"]["i"][order]
    for d in per_method.values():                        # align every method on the same row order
        o = np.argsort(d["i"]); assert (d["i"][o] == ref_i).all(); d["s"], d["p"], d["y"], d["i"] = d["s"][o], d["p"][o], d["y"][o], d["i"][o]
    yp = per_method["RF"]["y"]; rows = []
    for nm, d in per_method.items():
        mt = T.metrics(yp, d["p"]); rows.append({"method": nm, "group": d["grp"], "pr_auc_pooled": average_precision_score(yp, d["s"]), "roc_auc_pooled": roc_auc_score(yp, d["s"]),
                                                  "pr_auc_fold_mean": float(np.mean(d["pr"])), "pr_auc_fold_sd": float(np.std(d["pr"], ddof=1)), **mt})
    summ = pd.DataFrame(rows)
    # ---- paired bootstrap against the predeclared reference
    rng = np.random.default_rng(42); n = len(yp); draws = [rng.integers(0, n, n) for _ in range(B)]
    def stat(nm, ix): d = per_method[nm]; return average_precision_score(yp[ix], d["s"][ix]), T.metrics(yp[ix], d["p"][ix])["f1"]
    cmp = []
    for nm, d in per_method.items():
        if d["grp"] == "single": continue
        refs = ["RRCF", "RF"] if nm.endswith("[D3]") else ["RF"]
        for ref in refs: cmp.append((nm, ref))
    needed = {x for pair in cmp for x in pair}; boots = {x: np.array([stat(x, ix) for ix in draws]) for x in needed}; out = []
    for nm, ref in cmp:
        dpr = boots[nm][:, 0] - boots[ref][:, 0]; df1 = boots[nm][:, 1] - boots[ref][:, 1]
        p = lambda v: float(min(1, 2 * min((v <= 0).mean(), (v >= 0).mean())))
        out.append({"method": nm, "reference": ref, "d_pr_auc": float(dpr.mean()), "d_pr_auc_lo": float(np.percentile(dpr, 2.5)), "d_pr_auc_hi": float(np.percentile(dpr, 97.5)), "p_pr_auc": p(dpr),
                    "d_f1": float(df1.mean()), "d_f1_lo": float(np.percentile(df1, 2.5)), "d_f1_hi": float(np.percentile(df1, 97.5))})
    bt = pd.DataFrame(out); order_ = np.argsort(bt.p_pr_auc.to_numpy()); m_ = len(bt); adj = np.empty(m_); run_max = 0.0
    for rank, i in enumerate(order_): run_max = max(run_max, (m_ - rank) * bt.p_pr_auc.iloc[i]); adj[i] = min(1.0, run_max)
    bt["p_holm"] = adj
    official = bt.reference == bt.method.map(lambda s: "RRCF" if s.endswith("[D3]") else "RF")
    def verdict(r):
        if r.d_pr_auc_lo > 0 and r.p_holm < 0.05 and r.d_f1_hi >= 0: return "supported"
        if r.d_pr_auc_hi < 0: return "worse"
        return "not supported"
    bt["verdict_vs_reference"] = bt.apply(verdict, axis=1); bt["is_predeclared_reference"] = official
    # ---- diversity / error overlap / per-failure-type recall
    pos = yp == 1; spear = {}
    for grp_name, mask in (("normal rows", ~pos), ("failures", pos)):
        mat = np.column_stack([per_method[m.upper()]["s"][mask] for m in MODELS]); c = spearmanr(mat).statistic; spear[grp_name] = pd.DataFrame(c, index=MODELS, columns=MODELS)
    pd.concat(spear, names=["rows"]).to_csv(E.RESULTS / "phase1" / "ensemble_rank_correlation.csv")
    det = {m: per_method[m.upper()]["p"] & pos for m in MODELS}; any_det = det["if"] | det["eif"] | det["rrcf"]
    overlap = {"failures_in_pooled_DEV_outer_test": int(pos.sum()), "RF_detects": int(det["rf"].sum()), "any_detector_detects": int(any_det.sum()), "RF_only (no detector)": int((det["rf"] & ~any_det).sum()),
               "detector_only (RF misses)": int((any_det & ~det["rf"]).sum()), "none_detects": int((~det["rf"] & ~any_det & pos).sum())}
    fl = E.type_flags().iloc[ref_i]; trows = []
    for nm, d in per_method.items():
        for t in E.TYPES:
            m_ = fl[t].to_numpy() == 1
            if m_.sum(): trows.append({"method": nm, "type": t, "n": int(m_.sum()), "detected": int((d["p"] & m_).sum()), "recall": float((d["p"] & m_).sum() / m_.sum())})
    dd = E.RESULTS / "phase1"; summ.to_csv(dd / "ensemble_summary.csv", index=False); bt.to_csv(dd / "ensemble_bootstrap.csv", index=False); pd.DataFrame(folds).to_csv(dd / "ensemble_folds.csv", index=False)
    pd.DataFrame(trows).to_csv(dd / "ensemble_per_type.csv", index=False); pd.Series(overlap).to_csv(dd / "ensemble_error_overlap.csv", header=["count"])
    pd.set_option("display.width", 240); print(summ.round(3).drop(columns=["tn"]).to_string(index=False)); print(bt.round(3).to_string(index=False)); print(overlap)

if __name__ == "__main__": run()
