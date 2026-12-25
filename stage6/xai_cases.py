"""Stage 6 Phase 2, individual-record explanations ("why was this row flagged / missed?").
Case selection rule (fixed in advance, not outcome-picked): for each failure type (HDF, PWF, OSF, TWF, RNF) the failure row with the LOWEST row_index that the RF flags
(true positive) and the one with the lowest row_index that the RF misses (false negative), when they exist; plus the three explained normal rows with the highest RF probability
(false-alarm candidates). Rows are taken from the explained rows of stage6/xai_detectors.py (all failures + 60 random normals per fold).
Each case lists: raw sensor values and their z-score versus normal training rows, RF probability + flag + top SHAP inputs (probability units, additive), each detector's score,
flag at its clean max-F1 threshold, and its top sensors by occlusion SENSITIVITY (not additive). Explanations describe the models, not causes.
Usage: python -m stage6.xai_cases"""
import numpy as np, pandas as pd
from stage6 import engine6 as E, nested_scores as N, thresholds as T, xai_detectors as XD
OUT = E.RESULTS / "phase2"; SENS = XD.SENS; FEATS = ["RotSpeed", "ToolWear", "TempDiff", "Power", "Strain"]

def run():
    y = E.y_dev(); dev = E.dev(); raw = dev[SENS]; rf = pd.read_csv(OUT / "xai_rf_shap_oof.csv"); det = pd.read_csv(OUT / "xai_detectors_row_sensitivity.csv")
    mu = raw[y == 0].median(); sd = raw[y == 0].std(ddof=0)
    thr = {}                                                          # clean max-F1 threshold per (model, fold) from inner out-of-fold scores
    for m in ("rf", "if", "eif", "rrcf"):
        nest = N.load(m); thr[m] = [T.choose("max_f1", y[f["tr_idx"]], f["inner_oof"]) for f in nest]
    rf["rf_flag"] = [p >= thr["rf"][k] for p, k in zip(rf.proba, rf.fold)]; ex = set(det.row_index[det.model == "if"]); rf = rf[rf.row_index.isin(ex)]
    pick = []
    for t in ["HDF", "PWF", "OSF", "TWF", "RNF"]:
        g = rf[(rf[t] == 1)].sort_values("row_index"); a = g[g.rf_flag]; b = g[~g.rf_flag]
        if len(a): pick.append((t, "true positive (RF flags)", a.iloc[0]))
        if len(b): pick.append((t, "false negative (RF misses)", b.iloc[0]))
    for _, r in rf[rf.y == 0].sort_values("proba", ascending=False).head(3).iterrows(): pick.append(("normal", "highest-RF-probability normal row", r))
    rows = []
    for t, kind, r in pick:
        ri = int(r.row_index); k = int(r.fold); rec = {"failure_type": t, "case": kind, "row_index": ri, "fold": k, "Type": r.Type, "actual_failure": int(r.y)}
        for s in SENS: rec[f"{s}"] = float(raw.loc[ri, s]); rec[f"z_{s}"] = float((raw.loc[ri, s] - mu[s]) / sd[s])
        rec.update({"rf_probability": float(r.proba), "rf_threshold": thr["rf"][k], "rf_flag": bool(r.rf_flag)})
        sh = {f: float(r[f"shap_{f}"]) for f in FEATS}; top = sorted(sh, key=lambda f: -abs(sh[f]))[:3]; rec["rf_top_shap_inputs"] = "; ".join(f"{f} {sh[f]:+.3f}" for f in top); rec["rf_shap_base_value"] = float(r.base_value)
        for m in ("if", "eif", "rrcf"):
            d = det[(det.model == m) & (det.row_index == ri)]
            if len(d):
                d = d.iloc[0]; rec[f"{m}_score"] = float(d.score); rec[f"{m}_flag"] = bool(d.score >= thr[m][k]); sv = {s: float(d[f"gsens_{s}"]) for s in XD.GROUPS}
                rec[f"{m}_top_sensitivity_groups"] = "; ".join(f"{s} {sv[s]:+.3f}" for s in sorted(sv, key=lambda s: -sv[s])[:2])
        rows.append(rec)
    C = pd.DataFrame(rows); C.to_csv(OUT / "xai_cases.csv", index=False); pd.set_option("display.width", 300, "display.max_colwidth", 60)
    print(C[["failure_type", "case", "row_index", "Type", "rf_probability", "rf_flag", "rf_top_shap_inputs"] + [c for c in C.columns if c.endswith("_top_sensitivity_groups")]].to_string(index=False))
if __name__ == "__main__": run()
