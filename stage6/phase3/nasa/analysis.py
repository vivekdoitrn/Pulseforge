"""NASA Milling: descriptive analyses of the ALREADY COMPUTED out-of-case scores (no model is refitted, no new experiment, nothing about AI4I).
 * paired case-level bootstrap of PR-AUC/ROC-AUC differences (RF vs run-order baseline, IF vs EIF/RRCF, detectors vs prevalence), because 'is it better?' needs an interval, not two numbers;
 * per-case view (ROC-AUC inside each case where both classes exist) to show how much the pooled number hides;
 * exclusion check: the excluded run (case 12, run 1) has no VB, so it can be neither a healthy fit run nor a labelled/evaluated run.
Usage: python -m stage6.phase3.nasa.analysis"""
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score as ROC
from stage6.phase3.nasa import data as D, labels as L, experiments as X

CACHE = X.CACHE; RES = D.RES

def paired(R, a, b, thr, B=1000, seed=0):
    A = R[(R.threshold_mm == thr) & (R.model == a)].set_index("run_index"); Bm = R[(R.threshold_mm == thr) & (R.model == b)].set_index("run_index"); idx = A.index.intersection(Bm.index)
    d = pd.DataFrame({"case": A.loc[idx, "case"], "w": A.loc[idx, "worn"], "a": A.loc[idx, "score"], "b": Bm.loc[idx, "score"]}); groups = {c: g[["w", "a", "b"]].to_numpy() for c, g in d.groupby("case")}; cs = list(groups); rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        g = np.concatenate([groups[c] for c in rng.choice(cs, len(cs))])
        if len(np.unique(g[:, 0])) == 2: out.append((AP(g[:, 0], g[:, 1]) - AP(g[:, 0], g[:, 2]), ROC(g[:, 0], g[:, 1]) - ROC(g[:, 0], g[:, 2])))
    o = np.array(out); pt = (AP(d.w, d.a) - AP(d.w, d.b), ROC(d.w, d.a) - ROC(d.w, d.b))
    return {"threshold_mm": thr, "model_a": a, "model_b": b, "pr_auc_diff": pt[0], "pr_lo": np.percentile(o[:, 0], 2.5), "pr_hi": np.percentile(o[:, 0], 97.5), "roc_diff": pt[1], "roc_lo": np.percentile(o[:, 1], 2.5), "roc_hi": np.percentile(o[:, 1], 97.5)}

def run():
    R = pd.read_csv(CACHE / "nasa_run_scores.csv"); pairs = [("rf", "run_order"), ("rf", "if"), ("rf", "eif"), ("rf", "rrcf"), ("if", "eif"), ("if", "rrcf"), ("eif", "rrcf"), ("if", "prevalence"), ("eif", "prevalence"), ("rrcf", "prevalence"), ("run_order", "prevalence")]
    P = pd.DataFrame([paired(R, a, b, t) for t in (0.3, 0.2, 0.4) for a, b in pairs]); P.to_csv(RES / "nasa_paired_differences.csv", index=False)
    rows = []
    for (t, m, c), g in R.groupby(["threshold_mm", "model", "case"]):
        rows.append({"threshold_mm": t, "model": m, "case": c, "material": int(g.material.iloc[0]), "runs": len(g), "worn": int(g.worn.sum()), "roc_auc": ROC(g.worn, g.score) if g.worn.nunique() == 2 else np.nan})
    pc = pd.DataFrame(rows); pc.to_csv(RES / "nasa_per_case_roc.csv", index=False)
    meta, sig, ma, drop = D.load_runs(D.RAW / "mill.mat", return_all=True); ex = ma[drop].iloc[0]; kept = ma[~drop]
    chk = pd.DataFrame([{"check": "excluded run (case, run)", "value": f"{int(ex.case)}, {int(ex.run)}"}, {"check": "excluded run VB", "value": "missing (NaN)"},
        {"check": "excluded run could be a healthy fit run (VB < 0.15)", "value": bool(L.healthy(ma[drop]).any())}, {"check": "excluded run could be a labelled / evaluated run", "value": bool(L.usable(ma[drop]).any())},
        {"check": "runs evaluated in the experiments", "value": int(R[(R.threshold_mm == 0.3) & (R.model == "rf")].shape[0])}, {"check": "kept runs with measured VB", "value": int(kept.VB.notna().sum())},
        {"check": "evaluated runs all have measured VB and none is the excluded run", "value": bool(R.VB.notna().all() and not ((R.case == 12) & (R.run_index == -1)).any())},
        {"check": "cases with at least one evaluated run", "value": int(R.case.nunique())}]); chk.to_csv(RES / "nasa_exclusion_check.csv", index=False)
    print(P.round(3).to_string(index=False)); print(chk.to_string(index=False))
if __name__ == "__main__" and len(__import__("sys").argv) == 1: run()

# ---------------------------------------------------------------------------------------------------------------------------------
# Correction pass (v2 of the NASA report). Uses ONLY the saved out-of-case scores. The original result files (nasa_main_results.csv, nasa_paired_differences.csv,
# nasa_per_case_roc.csv, nasa_exclusion_check.csv) are NOT regenerated or edited. New files: nasa_chance_level_comparison.csv, nasa_prevalence_baseline_diagnostic.csv, nasa_pooling_check.csv.
# Usage: python -m stage6.phase3.nasa.analysis corrections
def corrections(B=2000, seed=0):
    R = pd.read_csv(CACHE / "nasa_run_scores.csv"); rows = []
    for (t, m), g in R.groupby(["threshold_mm", "model"]):
        g = g.dropna(subset=["score"]); arr = {c: h[["worn", "score"]].to_numpy() for c, h in g.groupby("case")}; cs = list(arr); rng = np.random.default_rng(seed); dap, droc = [], []
        for _ in range(B):
            x = np.concatenate([arr[c] for c in rng.choice(cs, len(cs))])
            if len(np.unique(x[:, 0])) == 2: dap.append(AP(x[:, 0], x[:, 1]) - x[:, 0].mean()); droc.append(ROC(x[:, 0], x[:, 1]) - 0.5)
        prev = g.worn.mean(); ap = AP(g.worn, g.score); ro = ROC(g.worn, g.score)
        rows.append({"threshold_mm": t, "model": m, "chance_pr_auc_worn_share": prev, "pr_auc": ap, "pr_auc_minus_chance": ap - prev, "lo": np.percentile(dap, 2.5), "hi": np.percentile(dap, 97.5),
                     "roc_auc": ro, "roc_auc_minus_0.5": ro - .5, "roc_lo": np.percentile(droc, 2.5), "roc_hi": np.percentile(droc, 97.5)})
    C = pd.DataFrame(rows); C.to_csv(RES / "nasa_chance_level_comparison.csv", index=False)
    g = R[(R.threshold_mm == L.WORN_MM) & (R.model == "prevalence")]; per = g.groupby("case").agg(runs=("worn", "size"), held_out_worn_share=("worn", "mean"), training_worn_share_used_as_score=("score", "first")).reset_index()
    r = np.random.default_rng(0); lab = g.worn.to_numpy(); rnd = [AP(lab, r.random(len(lab))) for _ in range(1000)]
    d = pd.DataFrame([{"item": "pooled worn share of the 146 evaluated runs (true chance level of PR-AUC)", "value": float(lab.mean())},
                      {"item": "PR-AUC measured for the 'prevalence' baseline", "value": float(AP(lab, g.score))},
                      {"item": "ROC-AUC measured for the 'prevalence' baseline", "value": float(ROC(lab, g.score))},
                      {"item": "mean PR-AUC of 1000 random score draws on the same labels (estimator bias is small and positive)", "value": float(np.mean(rnd))},
                      {"item": "number of distinct scores the baseline produced (one per held-out case, not one overall)", "value": int(g.score.nunique())},
                      {"item": "correlation: held-out case worn share vs training worn share used as its score", "value": float(per.held_out_worn_share.corr(per.training_worn_share_used_as_score))}])
    d.to_csv(RES / "nasa_prevalence_baseline_diagnostic.csv", index=False); per.to_csv(RES / "nasa_prevalence_baseline_per_case.csv", index=False)
    pc = pd.read_csv(RES / "nasa_per_case_roc.csv").dropna(subset=["roc_auc"]); pm = pd.read_csv(RES / "nasa_main_results.csv")[["threshold_mm", "model", "roc_auc"]].rename(columns={"roc_auc": "pooled_roc_auc"})
    s = pc.groupby(["threshold_mm", "model"]).roc_auc.agg(per_case_median="median", per_case_mean="mean", cases="count").reset_index().merge(pm, on=["threshold_mm", "model"])
    s["median_minus_pooled"] = s.per_case_median - s.pooled_roc_auc; s.to_csv(RES / "nasa_pooling_check.csv", index=False)
    print(C.round(3).to_string(index=False)); print(d.to_string(index=False)); print(s[s.threshold_mm == 0.3].round(3).to_string(index=False))

if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "corrections": corrections()
