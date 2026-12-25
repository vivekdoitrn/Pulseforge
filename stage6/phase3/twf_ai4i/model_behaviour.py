"""Stage 6 Phase 3, AI4I TWF investigation, step 3: how the four EXISTING models (frozen Stage 5 configurations) treat TWF rows.
DEV rows only. No model is refitted or changed: everything is computed from the cached Phase 1 out-of-fold scores (stage6/cache/nested_*) and thresholds,
plus Phase 2's out-of-fold RF SHAP table (read only). Scores come from 5 different fold models pooled into one vector (as in Phase 1), so pooled PR-AUC mixes the fold models' scales.
Comparison point: the empirical wear-only benchmark from wear_ceiling.py (out-of-fold, same folds). It is an empirical benchmark with its own noise, not an upper limit.
Usage: python -m stage6.phase3.twf_ai4i.model_behaviour"""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from stage6 import engine6 as E, nested_scores as N, thresholds as T
from stage6.phase3.twf_ai4i.audit import load, REGION_MIN, OUT

NAMES = {"if": "IF", "eif": "EIF", "rrcf": "RRCF", "rf": "RF"}

def pooled(model, y):
    nest = N.load(model); s = np.zeros(len(y)); flag = np.zeros(len(y), bool)
    for f in nest:
        thr = T.choose("max_f1", y[f["tr_idx"]], f["inner_oof"]); s[f["te_idx"]] = f["te_score"]; flag[f["te_idx"]] = f["te_score"] >= thr
    return s, flag

def recall_budget(yt, s, frac):
    o = np.argsort(-s, kind="stable"); k = int(round(frac * len(s))); return float(yt[o][:k].sum() / yt.sum())

def run():
    d = load(); y = d.y.to_numpy(); tw = d.TWF.to_numpy() == 1; oth = (y == 1) & ~tw; w = d.ToolWear.to_numpy(float); reg = w >= REGION_MIN
    bench = pd.read_csv(E.CACHE / "phase3" / "twf_ai4i" / "wear_benchmark_oof_scores.csv").set_index("row_index").loc[d.row_index]["wear_logistic"].to_numpy()
    S, FL = {}, {}
    for m in E.MODELS: S[m], FL[m] = pooled(m, y)
    rng = np.random.default_rng(0); n = len(y); idx = [rng.integers(0, n, n) for _ in range(2000)]; rows = []
    ap_b = np.array([average_precision_score(tw[i], bench[i]) for i in idx])
    for m in E.MODELS:
        s = S[m]; ap = average_precision_score(tw, s); boots = np.array([average_precision_score(tw[i], s[i]) for i in idx]); dlt = boots - ap_b
        rows.append({"model": NAMES[m], "twf_pr_auc": ap, "twf_pr_auc_ci_lo": np.percentile(boots, 2.5), "twf_pr_auc_ci_hi": np.percentile(boots, 97.5),
                     "d_pr_auc_vs_wear_only_benchmark": ap - average_precision_score(tw, bench), "d_ci_lo": np.percentile(dlt, 2.5), "d_ci_hi": np.percentile(dlt, 97.5),
                     "twf_roc_auc_vs_healthy": roc_auc_score(tw[(y == 0) | tw], s[(y == 0) | tw]), "twf_recall_at_clean_threshold": float(FL[m][tw].mean()), "twf_flagged": int(FL[m][tw].sum()), "twf_rows": int(tw.sum()),
                     "other_failure_recall_at_clean_threshold": float(FL[m][oth].mean()), "healthy_false_alarm_rate": float(FL[m][y == 0].mean()),
                     "twf_recall_at_5pct_alerts": recall_budget(tw, s, .05), "twf_recall_at_10pct_alerts": recall_budget(tw, s, .10),
                     "region_auc_twf_vs_other_rows_in_region": roc_auc_score(tw[reg], s[reg]), "region_auc_twf_vs_healthy_in_region": roc_auc_score(tw[reg & ((y == 0) | tw)], s[reg & ((y == 0) | tw)]),
                     "spearman_score_vs_wear_all_rows": float(stats.spearmanr(s, w)[0]), "spearman_score_vs_wear_in_region": float(stats.spearmanr(s[reg], w[reg])[0])})
    rows.append({"model": "wear-only logistic (benchmark)", "twf_pr_auc": average_precision_score(tw, bench), "twf_pr_auc_ci_lo": np.percentile(ap_b, 2.5), "twf_pr_auc_ci_hi": np.percentile(ap_b, 97.5), "twf_roc_auc_vs_healthy": roc_auc_score(tw[(y == 0) | tw], bench[(y == 0) | tw]),
                 "twf_recall_at_5pct_alerts": recall_budget(tw, bench, .05), "twf_recall_at_10pct_alerts": recall_budget(tw, bench, .10), "region_auc_twf_vs_other_rows_in_region": roc_auc_score(tw[reg], bench[reg]),
                 "region_auc_twf_vs_healthy_in_region": roc_auc_score(tw[reg & ((y == 0) | tw)], bench[reg & ((y == 0) | tw)]), "spearman_score_vs_wear_all_rows": float(stats.spearmanr(bench, w)[0]), "twf_rows": int(tw.sum())})
    R = pd.DataFrame(rows); R.to_csv(OUT / "twf_model_behaviour.csv", index=False)
    # recall of TWF by wear band at each model's clean threshold (alarm rate of every healthy row in the same band shown alongside)
    bands = [(0, 200), (200, 215), (215, 230), (230, 260)]; br = []
    for lo, hi in bands:
        for m in E.MODELS:
            inb = (w >= lo) & (w < hi); br.append({"wear_band": f"[{lo},{hi})", "model": NAMES[m], "twf_rows": int((tw & inb).sum()), "twf_flagged": int((FL[m] & tw & inb).sum()), "healthy_rows": int(((y == 0) & inb).sum()), "healthy_flagged": int((FL[m] & (y == 0) & inb).sum()),
                                                                          "healthy_alarm_rate": float(FL[m][(y == 0) & inb].mean()) if ((y == 0) & inb).any() else np.nan})
    pd.DataFrame(br).to_csv(OUT / "twf_recall_by_wear_band.csv", index=False)
    # the 33 TWF rows one by one
    sh = pd.read_csv(E.RESULTS / "phase2" / "xai_rf_shap_oof.csv").set_index("row_index"); det = pd.DataFrame({"row_index": d.row_index, "ToolWear": w, "Type": d.Type, "other_mode_flags": d[["HDF", "PWF", "OSF", "RNF"]].apply(lambda r: "+".join(c for c in r.index if r[c] == 1), axis=1),
                                                                                                       **{f"{NAMES[m]}_flag": FL[m] for m in E.MODELS}, **{f"{NAMES[m]}_score_percentile": pd.Series(S[m]).rank(pct=True).to_numpy() for m in E.MODELS}})[tw]
    det["RF_probability"] = S["rf"][tw]; det["RF_top_shap_input"] = [sh.loc[r, [c for c in sh.columns if c.startswith("shap_")]].abs().idxmax().replace("shap_", "") for r in det.row_index]; det.sort_values("ToolWear").to_csv(OUT / "twf_rows_detail.csv", index=False)
    # RF SHAP: what drives TWF rows versus healthy rows in the same wear region
    cols = [c for c in sh.columns if c.startswith("shap_")]; sub = sh[sh.index.isin(d.row_index[reg])]; g = []
    for name, m in [("TWF rows", sub.TWF == 1), ("healthy rows, ToolWear>=200", (sub.y == 0) & (sub.val_ToolWear >= 200)), ("healthy rows, ToolWear 190-200", (sub.y == 0) & (sub.val_ToolWear < 200))]:
        g.append({"group": name, "n": int(m.sum()), **{c.replace("shap_", "mean_shap_"): float(sub.loc[m, c].mean()) for c in cols}, "mean_rf_probability": float(sub.loc[m, "proba"].mean())})
    pd.DataFrame(g).to_csv(OUT / "twf_rf_shap_region.csv", index=False)
    pd.set_option("display.width", 260); print(R.round(3).T.to_string()); print(pd.DataFrame(br).pivot(index="wear_band", columns="model", values="twf_flagged").to_string()); print(pd.DataFrame(g).round(3).to_string(index=False)); print(det.round(3).head(40).to_string(index=False))

if __name__ == "__main__": run()
