"""Stage 6 Phase 2, Part 2: robustness of the four EXISTING models (frozen Stage 5 configurations) under controlled, offline corruption.
DEV rows only. Same 5 outer folds as Phase 1 (RRCF: first 3 folds, reduced scenario list, because its scoring is slow).

Protocol per (model, fold): fit on CLEAN outer-train rows; score (a) the clean outer-test rows and (b) corrupted copies of the same test rows
(stage6/perturbations.py). The clean block is checked against the cached Phase 1 score (determinism / correctness check). Thresholds are the Phase 1
max-F1 thresholds chosen on CLEAN inner out-of-fold scores of the outer-train rows, so a corrupted test set is judged with the operating point the model
would really have. Threshold-free metrics (PR-AUC, ROC-AUC) are reported alongside.
Shift experiments:
  (a) covariate-shift resampling of the clean test scores (no refit needed): test rows resampled with weights tilted toward high ToolWear, low RotSpeed or Type H.
  (b) training-coverage shift: models trained only on outer-train rows with ToolWear below the outer-train median, scored on the held-out rows at or above that
      median, versus the full-train model scored on exactly the same rows. Threshold-free metrics only (no inner CV was run for the restricted training set).
Usage: python -m stage6.robustness run MODEL | summarize"""
import json, sys, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from stage5 import scorers
from stage6 import engine6 as E, nested_scores as N, perturbations as P, thresholds as T
from src import features as F

OUT = E.RESULTS / "phase2"; CACHE = E.CACHE / "phase2"; OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
FOLDS = {"if": range(5), "eif": range(5), "rf": range(5), "rrcf": range(3)}
def path(model, k): return CACHE / f"rob_{model}_f{k}.npz"

def run(model: str):
    fs, params = E.config(model); y = E.y_dev(); dev = E.dev(); raw = dev[P.SENSORS].reset_index(drop=True); sc = scorers.get_scorer(model, params)
    X = E.X_for(fs); nested = N.load(model); scen = P.scenarios(model); outer = {k: (tr, te) for k, _, tr, te in E.outer_folds(5)}
    for k in FOLDS[model]:
        if path(model, k).exists(): continue
        t0 = time.time(); tr, te = outer[k]; ref = P.reference(raw.iloc[tr][y[tr] == 0]); rt = raw.iloc[te].reset_index(drop=True)
        blocks = [X[te]]; digests = ["clean"]
        for s in scen:
            c = P.apply(rt, ref, s); blocks.append(F.build(c, fs).to_numpy()); digests.append(P.digest(c))
        big = np.vstack(blocks); n = len(te)
        scores = sc(X[tr], y[tr], big).reshape(len(blocks), n)
        ref_clean = nested[k]["te_score"]; err = float(np.max(np.abs(scores[0] - ref_clean)))
        assert err < 1e-6 * max(1.0, np.abs(ref_clean).max()), f"{model} fold {k}: clean block differs from the cached Phase 1 score by {err}"
        # (b) training-coverage shift
        cut = float(np.median(raw.iloc[tr]["ToolWear"])); lo = tr[raw.iloc[tr]["ToolWear"].to_numpy() < cut]; hi_mask = rt["ToolWear"].to_numpy() >= cut
        s_low = sc(X[lo], y[lo], X[te][hi_mask]) if y[lo].sum() > 0 or model != "rf" else np.full(hi_mask.sum(), np.nan)
        np.savez_compressed(path(model, k), scores=scores, digests=np.array(digests), scen=np.array([json.dumps(s) for s in scen]), cut=cut,
                            hi_mask=hi_mask, s_low=s_low, n_low_train=len(lo), n_low_fail=int(y[lo].sum()), max_clean_err=err)
        print(model, "fold", k, f"{time.time() - t0:.0f}s  clean-block max abs diff vs Phase 1 cache = {err:.2e}", flush=True)

def _pred_metrics(yt, s, thr):
    m = T.metrics(yt, s >= thr); return {"pr_auc": float(average_precision_score(yt, s)), "roc_auc": float(roc_auc_score(yt, s)), **{k: m[k] for k in ("precision", "recall", "f1", "fp", "fn", "alerts_per_1000")}}

def summarize():
    y = E.y_dev(); runs, shifts_a, shifts_b, man = [], [], [], []
    dev = E.dev(); raw = dev[P.SENSORS].reset_index(drop=True); mtype = E.machine_type().to_numpy(); outer = {k: (tr, te) for k, _, tr, te in E.outer_folds(5)}
    for model in E.MODELS:
        nested = N.load(model)
        for k in FOLDS[model]:
            z = np.load(path(model, k)); scores = z["scores"]; scen = [json.loads(s) for s in z["scen"]]; tr, te = outer[k]; yt = y[te]
            thr = T.choose("max_f1", y[tr], nested[k]["inner_oof"]); runs.append({"model": model, "fold": k, "scenario": "clean", "family": "clean", "seed": -1, **_pred_metrics(yt, scores[0], thr), "threshold": thr})
            for i, s in enumerate(scen, start=1):
                runs.append({"model": model, "fold": k, "scenario": s["name"], "family": s["family"], "seed": s["seed"], **_pred_metrics(yt, scores[i], thr), "threshold": thr})
                man.append({"model": model, "fold": k, "scenario": s["name"], "seed": s["seed"], "sha16": str(z["digests"][i])})
            # (a) covariate shift on clean scores
            ref = P.reference(raw.iloc[tr][y[tr] == 0]); rt = raw.iloc[te].reset_index(drop=True); s0 = scores[0]
            for name, w in {"wear_tilt_+1": P.tilt_weights(rt, ref, "ToolWear", 1.0), "wear_tilt_+2": P.tilt_weights(rt, ref, "ToolWear", 2.0),
                            "speed_tilt_-1": P.tilt_weights(rt, ref, "RotSpeed", -1.0), "speed_tilt_-2": P.tilt_weights(rt, ref, "RotSpeed", -2.0),
                            "typeH_x5": P.type_weights(mtype[te], 5.0), "none": np.full(len(te), 1 / len(te))}.items():
                for seed in range(20):
                    idx = np.random.default_rng(3000 + seed).choice(len(te), size=len(te), replace=True, p=w)
                    if yt[idx].sum() == 0: continue
                    shifts_a.append({"model": model, "fold": k, "shift": name, "seed": seed, "prevalence": float(yt[idx].mean()), **_pred_metrics(yt[idx], s0[idx], thr)})
            # (b) training coverage
            hm = z["hi_mask"]; yh = yt[hm]
            if yh.sum() > 0 and not np.isnan(z["s_low"]).any():
                shifts_b.append({"model": model, "fold": k, "n_test_high_wear": int(hm.sum()), "failures_high_wear": int(yh.sum()), "n_low_train": int(z["n_low_train"]), "failures_in_low_train": int(z["n_low_fail"]),
                                 "pr_auc_full_train": float(average_precision_score(yh, s0[hm])), "pr_auc_low_wear_train": float(average_precision_score(yh, z["s_low"])),
                                 "roc_auc_full_train": float(roc_auc_score(yh, s0[hm])), "roc_auc_low_wear_train": float(roc_auc_score(yh, z["s_low"]))})
    runs = pd.DataFrame(runs); runs.to_csv(OUT / "robustness_runs.csv", index=False); pd.DataFrame(man).to_csv(OUT / "robustness_manifest.csv", index=False)
    # per fold: average over seeds within a scenario name, then difference to the clean value of the same fold
    pf = runs.groupby(["model", "fold", "family", "scenario"], as_index=False).mean(numeric_only=True)
    clean = pf[pf.family == "clean"].set_index(["model", "fold"]); mets = ["pr_auc", "roc_auc", "precision", "recall", "f1", "fp", "alerts_per_1000"]; rows = []
    for (m, fam, sc), g in pf[pf.family != "clean"].groupby(["model", "family", "scenario"]):
        g = g.set_index("fold"); c = clean.loc[m].loc[g.index]; r = {"model": m, "family": fam, "scenario": sc, "folds": len(g)}
        for k in mets:
            d = (g[k] - c[k]).to_numpy(); r[f"clean_{k}"] = float(c[k].mean()); r[f"{k}"] = float(g[k].mean()); r[f"d_{k}"] = float(d.mean())
            r[f"d_{k}_ci_lo"], r[f"d_{k}_ci_hi"] = (stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) if len(d) > 2 and d.std() > 0 else (float("nan"),) * 2)
        r["pr_auc_retained"] = r["pr_auc"] / r["clean_pr_auc"]; rows.append(r)
    S = pd.DataFrame(rows); S.to_csv(OUT / "robustness_summary.csv", index=False)
    fam = S.groupby(["model", "family"], as_index=False).agg(mean_pr_auc_retained=("pr_auc_retained", "mean"), worst_pr_auc_retained=("pr_auc_retained", "min"),
                                                         mean_d_alerts_per_1000=("d_alerts_per_1000", "mean"), mean_d_f1=("d_f1", "mean"), mean_d_recall=("d_recall", "mean"))
    fam.to_csv(OUT / "robustness_family_all_available.csv", index=False)   # NOT comparable across models: RRCF used a reduced scenario list and 3 folds
    # MODEL COMPARISON: only folds 0-2 (every model has them) and only the scenarios every model was run on (the pre-declared RRCF subset)
    common = sorted(set(runs[runs.model == "rrcf"].scenario.unique()) - {"clean"}); pf3 = pf[pf.fold.isin([0, 1, 2])]; cm = []
    for m in E.MODELS:
        g = pf3[pf3.model == m]; cl = float(g[g.family == "clean"].pr_auc.mean()); clr = float(g[g.family == "clean"].roc_auc.mean())
        for sc in common:
            h = g[g.scenario == sc]; cm.append({"model": m, "family": h.family.iloc[0], "scenario": sc, "clean_pr_auc": cl, "pr_auc": float(h.pr_auc.mean()), "pr_auc_retained": float(h.pr_auc.mean()) / cl,
                                                "roc_auc_retained": float(h.roc_auc.mean()) / clr, "d_f1": float((h.set_index("fold").f1 - g[g.family == "clean"].set_index("fold").f1).mean()),
                                                "d_recall": float((h.set_index("fold").recall - g[g.family == "clean"].set_index("fold").recall).mean()), "d_alerts_per_1000": float((h.set_index("fold").alerts_per_1000 - g[g.family == "clean"].set_index("fold").alerts_per_1000).mean())})
    CM = pd.DataFrame(cm); CM.to_csv(OUT / "robustness_common_scenarios.csv", index=False)
    famc = CM.groupby(["model", "family"], as_index=False).agg(scenarios=("scenario", "nunique"), mean_pr_auc_retained=("pr_auc_retained", "mean"), worst_pr_auc_retained=("pr_auc_retained", "min"),
                                                               mean_roc_auc_retained=("roc_auc_retained", "mean"), mean_d_f1=("d_f1", "mean"), mean_d_recall=("d_recall", "mean"), mean_d_alerts_per_1000=("d_alerts_per_1000", "mean"))
    famc.to_csv(OUT / "robustness_family_common.csv", index=False); rk = []
    for m in E.MODELS:
        g = CM[CM.model == m]; rk.append({"model": m, "n_scenarios": len(g), "folds": "0-2", "clean_pr_auc": float(g.clean_pr_auc.iloc[0]), "mean_pr_auc_retained": float(g.pr_auc_retained.mean()),
                                          "median_pr_auc_retained": float(g.pr_auc_retained.median()), "worst_pr_auc_retained": float(g.pr_auc_retained.min()), "worst_scenario": g.loc[g.pr_auc_retained.idxmin(), "scenario"],
                                          "mean_roc_auc_retained": float(g.roc_auc_retained.mean()), "mean_d_alerts_per_1000": float(g.d_alerts_per_1000.mean())})
    rk = pd.DataFrame(rk); rk["rank_by_mean_retained"] = rk.mean_pr_auc_retained.rank(ascending=False).astype(int); rk.to_csv(OUT / "robustness_ranking.csv", index=False)
    A = pd.DataFrame(shifts_a); A.to_csv(OUT / "shift_covariate_runs.csv", index=False)
    Aa = A.groupby(["model", "fold", "shift"], as_index=False).mean(numeric_only=True); base = Aa[Aa["shift"] == "none"].set_index(["model", "fold"])
    sa = []
    for (m, sh), g in Aa[Aa["shift"] != "none"].groupby(["model", "shift"]):
        g = g.set_index("fold"); b = base.loc[m].loc[g.index]; sa.append({"model": m, "shift": sh, "folds": len(g), "prevalence_shifted": float(g.prevalence.mean()), "prevalence_unshifted": float(b.prevalence.mean()),
                                                                           **{f"{k}": float(g[k].mean()) for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "alerts_per_1000")},
                                                                           "d_pr_auc": float((g.pr_auc - b.pr_auc).mean()), "d_roc_auc": float((g.roc_auc - b.roc_auc).mean()), "d_recall": float((g.recall - b.recall).mean())})
    pd.DataFrame(sa).to_csv(OUT / "shift_covariate.csv", index=False)
    B = pd.DataFrame(shifts_b); B.to_csv(OUT / "shift_train_wear_folds.csv", index=False)
    Bm = B.drop(columns="fold").groupby("model", as_index=False).mean(numeric_only=True); Bm["d_pr_auc"] = Bm.pr_auc_low_wear_train - Bm.pr_auc_full_train; Bm["d_roc_auc"] = Bm.roc_auc_low_wear_train - Bm.roc_auc_full_train
    Bm.to_csv(OUT / "shift_train_wear.csv", index=False)
    pd.set_option("display.width", 220); print(rk.round(3).to_string(index=False)); print(famc.round(3).to_string(index=False)); print(pd.DataFrame(sa).round(3).to_string(index=False)); print(Bm.round(3).to_string(index=False))

def examples():
    """Write one example corrupted copy per family (fold 0 outer-test rows, seed 0) as CSV. The original dataset is only read, never written."""
    out = OUT / "perturbed_examples"; out.mkdir(exist_ok=True); y = E.y_dev(); dev = E.dev(); raw = dev[P.SENSORS].reset_index(drop=True); k, rep, tr, te = E.outer_folds(5)[0]
    ref = P.reference(raw.iloc[tr][y[tr] == 0]); rt = raw.iloc[te].reset_index(drop=True); want = {"noise_1.0", "missing_0.2", "sensor_missing_Torque", "bias_Torque_+1.0sd", "gain_Torque_x1.1"}
    for sc in P.scenarios("if"):
        if sc["name"] in want and sc["seed"] in (-1, 0):
            c = P.apply(rt, ref, sc); c.insert(0, "row_index", dev.index[te]); c.to_csv(out / f"fold0_{sc['name']}.csv", index=False); print("wrote", sc["name"], P.digest(c.drop(columns="row_index")))
    clean = rt.copy(); clean.insert(0, "row_index", dev.index[te]); clean.to_csv(out / "fold0_clean_reference.csv", index=False)

def rrcf_repeatability():
    """RRCF scores a probe row by inserting it into trees that use their own random stream, so a row's score depends on where it sits in the query set.
    Re-score the CLEAN outer-test rows in reversed order (different stream positions) and compare PR-AUC with the cached Phase 1 value: this is the pure scoring noise."""
    fs, params = E.config("rrcf"); X = E.X_for(fs); y = E.y_dev(); sc = scorers.get_scorer("rrcf", params); nested = N.load("rrcf"); rows = []
    for k, rep, tr, te in E.outer_folds(5):
        if k not in FOLDS["rrcf"]: continue
        s = sc(X[tr], y[tr], X[te][::-1])[::-1]; c = nested[k]["te_score"]
        rows.append({"fold": k, "pr_auc_cached": float(average_precision_score(y[te], c)), "pr_auc_reversed_order": float(average_precision_score(y[te], s)), "roc_auc_cached": float(roc_auc_score(y[te], c)),
                     "roc_auc_reversed_order": float(roc_auc_score(y[te], s)), "spearman": float(stats.spearmanr(c, s)[0]), "max_abs_score_diff": float(np.max(np.abs(c - s)))})
    d = pd.DataFrame(rows); d.to_csv(OUT / "rrcf_scoring_repeatability.csv", index=False); print(d.round(4).to_string(index=False))

if __name__ == "__main__":
    {"examples": examples, "repeat": rrcf_repeatability, "run": lambda: run(sys.argv[2]), "summarize": summarize}[sys.argv[1]]()
