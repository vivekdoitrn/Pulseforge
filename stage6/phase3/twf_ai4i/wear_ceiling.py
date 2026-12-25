"""Stage 6 Phase 3, AI4I TWF investigation, step 2: an EMPIRICAL wear-only benchmark and a test of whether anything besides wear carries TWF information.
DEV rows only. These are investigative probes, NOT new models for PulseForge: nothing here is added to run_pipeline.py or replaces IF/EIF/RRCF/RF.
(a) Wear-only benchmark: using ToolWear alone, how well can TWF be ranked? Fitted out-of-fold on the same 5 outer DEV folds as Phase 1 (isotonic hazard curve, logistic on wear, and the plain rule "ToolWear >= 200").
    This is an empirical benchmark measured with 33 DEV TWF rows. It is NOT a theoretical upper bound: another estimator, other information or more data could do better or worse, and its own estimate is noisy (confidence interval given).
(b) Within the high-wear region (ToolWear >= 190, 888 DEV rows): cross-validated AUC for TWF using wear only versus wear plus every other input, and a permutation test of whether the other inputs add anything beyond wear.
Usage: python -m stage6.phase3.twf_ai4i.wear_ceiling"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from stage6 import engine6 as E
from stage6.phase3.twf_ai4i.audit import load, REGION_MIN, OUT
from src import features as F

def recall_at_budget(y, s, wear, frac):
    o = np.lexsort((-wear, -s)); k = int(round(frac * len(y))); return float(y[o][:k].sum() / y.sum())   # ties in score are broken by ToolWear (still wear-only information)

def benchmark(d):
    y = d.TWF.to_numpy(); w = d.ToolWear.to_numpy(float); score = {m: np.zeros(len(d)) for m in ("wear_isotonic", "wear_logistic", "rule_wear_ge_200")}
    for k, rep, tr, te in E.outer_folds(5):
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0).fit(w[tr], y[tr]); score["wear_isotonic"][te] = iso.predict(w[te])
        lg = LogisticRegression(C=1e6, max_iter=1000).fit(w[tr, None], y[tr]); score["wear_logistic"][te] = lg.predict_proba(w[te, None])[:, 1]
        score["rule_wear_ge_200"][te] = (w[te] >= 200).astype(float)
    rng = np.random.default_rng(0); B = 2000; n = len(y); idx = [rng.integers(0, n, n) for _ in range(B)]; rows = []; curves = []
    for m, s in score.items():
        ap = lambda i: average_precision_score(y[i], s[i]) if y[i].sum() else np.nan
        boots = np.array([ap(i) for i in idx]); lo, hi = np.nanpercentile(boots, [2.5, 97.5]); thr = 0.5 if m == "rule_wear_ge_200" else None
        rows.append({"benchmark": m, "pr_auc": average_precision_score(y, s), "pr_auc_ci_lo": lo, "pr_auc_ci_hi": hi, "roc_auc": roc_auc_score(y, s), "recall_at_5pct_alerts": recall_at_budget(y, s, w, .05), "recall_at_10pct_alerts": recall_at_budget(y, s, w, .10),
                     "base_rate": float(y.mean())})
        p, r, _ = precision_recall_curve(y, s); curves.append(pd.DataFrame({"benchmark": m, "precision": p, "recall": r}))
    r200 = score["rule_wear_ge_200"] == 1; rows.append({"benchmark": "rule_wear_ge_200 (as a yes/no alarm)", "precision": float(y[r200].mean()), "recall": float(y[r200].sum() / y.sum()), "alerts": int(r200.sum()), "alerts_per_1000": float(r200.mean() * 1000), "base_rate": float(y.mean())})
    pd.DataFrame(rows).to_csv(OUT / "twf_wear_benchmark.csv", index=False); pd.concat(curves).to_csv(OUT / "twf_wear_benchmark_curves.csv", index=False)
    pd.DataFrame({"row_index": d.row_index, **score}).to_csv(E.CACHE / "phase3" / "twf_ai4i" / "wear_benchmark_oof_scores.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False)); return score

def region_information(d, B_perm=100):
    reg = d.ToolWear >= REGION_MIN; r = d[reg].reset_index(drop=True); y = r.TWF.to_numpy()
    X = F.build(r[E.ORIGINAL], "F8_derived_only"); X["AirTemp"] = r.AirTemp.to_numpy(); X["ProcessTemp"] = r.ProcessTemp.to_numpy(); X["Torque"] = r.Torque.to_numpy(); X["TypeH"] = (r.Type == "H").astype(int).to_numpy(); X["TypeL"] = (r.Type == "L").astype(int).to_numpy()
    other = [c for c in X.columns if c != "ToolWear"]; Xv = X.to_numpy(float); wi = list(X.columns).index("ToolWear"); oi = [list(X.columns).index(c) for c in other]
    cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(Xv, y))
    models = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)), "random_forest": lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=0, n_jobs=1)}
    def cv_auc(M, cols, rows_perm=None):
        aucs = []
        for tr, te in cv:
            A = Xv[:, cols].copy()
            if rows_perm is not None: A[:, [c for c, ci in enumerate(cols) if ci != wi]] = Xv[rows_perm][:, [ci for ci in cols if ci != wi]]       # permute only the non-wear columns jointly across rows
            m = M().fit(A[tr], y[tr]); aucs.append(roc_auc_score(y[te], m.predict_proba(A[te])[:, 1]))
        return float(np.mean(aucs))
    rows, perm = [], []; rng = np.random.default_rng(1); si = list(X.columns).index("Strain")
    # Strain = ToolWear x Torque contains wear information, so the "other inputs" are also tested without it
    sets = {"all_inputs": list(range(Xv.shape[1])), "all_inputs_without_Strain": [i for i in range(Xv.shape[1]) if i != si]}
    for name, M in models.items():
        a_w = cv_auc(M, [wi])
        for sname, cols in sets.items():
            a_all = cv_auc(M, cols); a_oth = cv_auc(M, [c for c in cols if c != wi])
            null = [cv_auc(M, cols, rows_perm=rng.permutation(len(y))) - a_w for _ in range(B_perm)]; obs = a_all - a_w
            rows.append({"model": name, "input_set": sname, "region_rows": len(r), "twf_rows": int(y.sum()), "cv_auc_wear_only": a_w, "cv_auc_with_other_inputs": a_all, "cv_auc_other_inputs_without_wear": a_oth, "added_by_other_inputs": obs,
                         "perm_null_mean_added": float(np.mean(null)), "perm_p_added_one_sided": float((1 + np.sum(np.array(null) >= obs)) / (1 + B_perm))})
            perm += [{"model": name, "input_set": sname, "null_added_auc": v} for v in null]; print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "twf_region_information.csv", index=False); pd.DataFrame(perm).to_csv(E.CACHE / "phase3" / "twf_ai4i" / "region_permutation_null.csv", index=False)

if __name__ == "__main__":
    d = load()
    if not (OUT / 'twf_wear_benchmark.csv').exists(): benchmark(d)
    region_information(d)
