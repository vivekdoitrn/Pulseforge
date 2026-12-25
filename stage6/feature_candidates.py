"""Stage 6, Experiment 3: additional physics-motivated feature candidates, each tested ALONE on top of the frozen Stage 5 inputs.
The Stage 5 features (TempDiff, Power, Strain) and feature sets are preserved: candidates live only here and are added to a copy of the base matrix.

Predeclared procedure (written before looking at any result):
  Step 1  redundancy screen: a candidate with |Pearson| > 0.95 against any base column is rejected without being scored (linear redundancy hurts every model);
          for the Random Forest, whose splits do not change under a monotone transform, a candidate with |Spearman| > 0.999 against a base column is also rejected.
          AMENDMENT (made before any candidate except dT_over_speed on IF had been scored; the amendment does not depend on that result): version 1 of this
          rule used |Spearman| > 0.95 for all models. That wrongly rejected LogWear and Wear2 for the isolation/distance-based detectors, for which a monotone
          transform DOES change where random cuts fall - the very reason they were proposed. The version-1 outputs are kept as *_rule_v1.csv.
  Step 2  add-one test: base set vs base + candidate on the same 15 DEV folds (RRCF: the 5-fold cheaper screening config, as in Stage 5),
          paired by fold, Nadeau-Bengio corrected t-test; Holm correction over ALL (candidate, model) tests.
  Step 3  accept for a model only if  mean PR-AUC gain >= 0.01  AND  Holm-adjusted p < 0.05  AND  block-held-out CV PR-AUC is not worse by more than 0.01
          (block CV is run for every candidate whose raw p < 0.05 and gain >= 0.01).
Rejected candidates stay documented. Nothing is added to src/features.py in this phase.
Candidates (why each could help; none uses a label, a flag, Type, or a hard-coded rule threshold):
  dT_over_speed   TempDiff / RotSpeed       heat removed per revolution: low cooling margin at low speed is the HDF situation, as a ratio instead of the product SpeedDT that failed in Stage 5
  LogWear         log(1 + ToolWear)          compresses the wear axis; matters only for methods that cut or measure distance on the raw axis
  TorquePerSpeed  Torque / RotSpeed          load relative to speed (a different combination from Power = Torque x Speed)
  Wear2           ToolWear^2                 TWF hazard grows faster than linearly with wear (Stage 5 hazard table); smooth, no threshold
  TempRatio       ProcessTemp / AirTemp      a plain 'relative temperature' idea; expected to be redundant with TempDiff
Usage: python -m stage6.feature_candidates MODEL   (rf | if | eif | rrcf)"""
import json, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score
from stage4.evaluate import corrected_paired_t
from stage6 import engine6 as E

CANDS = {"dT_over_speed": lambda d: d["TempDiff"] / d["RotSpeed"], "LogWear": lambda d: np.log1p(d["ToolWear"]), "TorquePerSpeed": lambda d: d["Torque"] / d["RotSpeed"],
         "Wear2": lambda d: d["ToolWear"] ** 2, "TempRatio": lambda d: d["ProcessTemp"] / d["AirTemp"]}

def _frames(base_fs):
    full = E.F.add_engineered(E.dev()[E.ORIGINAL]); base = E.F.build(E.dev()[E.ORIGINAL], base_fs)
    return full, base, pd.DataFrame({k: f(full) for k, f in CANDS.items()})

def redundancy():
    rows = []
    for fs in ("F8_derived_only", "F7_core3_noabs"):
        full, base, cand = _frames(fs)
        for c in cand:
            pe = max(abs(np.corrcoef(cand[c], base[b])[0, 1]) for b in base); sp = max(abs(stats.spearmanr(cand[c], base[b]).statistic) for b in base)
            rows.append({"base_set": fs, "candidate": c, "max_abs_pearson": pe, "max_abs_spearman": sp, "pearson_gt_0.95": bool(pe > 0.95), "spearman_gt_0.999": bool(sp > 0.999)})
    df = pd.DataFrame(rows); df.to_csv(E.RESULTS / "phase1" / "features_redundancy.csv", index=False); return df

def block_cv(model, X, params=None):
    """Leave-one-block-out (1,000 consecutive file rows) on DEV; pooled PR-AUC. Same idea as Stage 5 grouped_cv."""
    y = E.y_dev(); g = E.dev()["row_index"].to_numpy() // 1000; sc = E.scorer(model, params); pooled = np.zeros(len(y))
    for b in sorted(set(g)):
        te = g == b; pooled[te] = sc(X[~te], y[~te], X[te])
    return float(average_precision_score(y, pooled))

def run(model):
    fs, params = E.config(model); fold_ids = set(range(5)) if model == "rrcf" else set(range(15)); params = E.RRCF_SCREEN if model == "rrcf" else params
    red = redundancy(); red = red[red.base_set == fs]; full, base, cand = _frames(fs); Xb = base.to_numpy(); y = E.y_dev()
    b = E.fold_table(E.cv_scores(model, Xb, fold_ids, params)); rows = []
    for c in cand:
        r = red[red.candidate == c].iloc[0]
        row = {"model": model, "base_set": fs, "candidate": c, "folds": len(fold_ids), "redundant": False, "max_abs_corr": r.max_abs_pearson, "base_pr_auc": b.pr_auc.mean()}
        red_now = bool(r["pearson_gt_0.95"] or (model == "rf" and r["spearman_gt_0.999"])); row["redundant"] = red_now
        row["max_abs_corr"] = r.max_abs_pearson
        if red_now: row["verdict"] = "rejected: redundant (not scored)"; rows.append(row); continue
        t = E.fold_table(E.cv_scores(model, np.column_stack([Xb, cand[c].to_numpy()]), fold_ids, params)); d, tt, p = corrected_paired_t(t.pr_auc.to_numpy(), b.pr_auc.to_numpy())
        row.update({"cand_pr_auc": t.pr_auc.mean(), "gain": d, "p_raw": p, "base_roc": b.roc_auc.mean(), "cand_roc": t.roc_auc.mean(), "base_recall5": b.recall_at_5pct.mean(), "cand_recall5": t.recall_at_5pct.mean()})
        for ty in E.TYPES: row[f"d_recall5_{ty}"] = float(np.nanmean(t[f"recall5_{ty}"]) - np.nanmean(b[f"recall5_{ty}"]))
        if d >= 0.01 and p < 0.05:
            row["block_base"] = block_cv(model, Xb, params); row["block_cand"] = block_cv(model, np.column_stack([Xb, cand[c].to_numpy()]), params)
        rows.append(row); print(model, c, f"gain {d:+.4f} p={p:.3f}", flush=True)
    out = pd.DataFrame(rows); out.to_csv(E.RESULTS / "phase1" / f"features_{model}.csv", index=False); print(out.round(4).to_string())

if __name__ == "__main__": run(sys.argv[1])
