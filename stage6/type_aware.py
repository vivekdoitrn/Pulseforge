"""Stage 6, Experiment 2: can machine Type (L, M, H) improve failure detection?

Type is a product-quality attribute that is known when an observation arrives, so using it at inference time is not leakage. It is NOT a failure flag.
Parts (each compared with the frozen Stage 5 model on the same DEV folds):
  A  performance by Type          pooled outer-test scores of the 4 models, split by Type            (nested DEV scores, first repeat)
  B  Type-aware thresholds        global max-F1 threshold vs one threshold per Type vs per-Type equal false-alarm rate (thresholds from outer-train only)
  C  Type as a model input        two dummy columns (TypeM, TypeH) added to the Stage 5 inputs        (RF/IF/EIF 15 folds; RRCF 5 folds, screening config)
  D  separate model per Type      one model per Type, fitted only on that Type's outer-train rows      (RF/IF/EIF 15 folds)
  E  Type-specific feature behaviour  feature distributions by Type (DEV rows)
Predeclared success rule for C and D: mean PR-AUC gain >= 0.01 AND corrected paired-t p < 0.05 (one test per model and variant; reported raw and Holm-adjusted).
For B: pooled F1 difference vs the global threshold with a paired-bootstrap 95% interval entirely above 0.
Limitation stated up front: Type H has only about 15 failures in the DEV rows (21 in the whole file), so every H-specific number has a very wide interval.
Usage: python -m stage6.type_aware nested | rf | if | eif | rrcf"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from stage4.evaluate import corrected_paired_t
from stage6 import engine6 as E, nested_scores as N, thresholds as T

TY = ["L", "M", "H"]
def _typ(): return E.machine_type().to_numpy()

def _boot(fn, n, B=1000, seed=42):
    rng = np.random.default_rng(seed); v = np.array([fn(rng.integers(0, n, n)) for _ in range(B)], float); return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))

def part_ABE():
    y = E.y_dev(); typ = _typ(); data = {m: N.load(m) for m in E.MODELS}; d = E.RESULTS / "phase1"; fl = E.type_flags()
    # ---- E: feature behaviour (DEV rows)
    X = E.F.build(E.dev()[E.ORIGINAL], "F8_derived_only"); rows = []
    for t in TY:
        for c in X.columns:
            v = X[c].to_numpy(); rows.append({"type": t, "feature": c, "mean_normal": v[(typ == t) & (y == 0)].mean(), "sd_normal": v[(typ == t) & (y == 0)].std(), "mean_failure": v[(typ == t) & (y == 1)].mean() if ((typ == t) & (y == 1)).any() else np.nan})
    pd.DataFrame(rows).to_csv(d / "type_feature_behaviour.csv", index=False)
    comp = pd.DataFrame({t: {"rows": int((typ == t).sum()), "failures": int(y[typ == t].sum()), "failure_rate": float(y[typ == t].mean()), **{f: int(fl[f].to_numpy()[typ == t].sum()) for f in E.TYPES}} for t in TY}).T
    comp.to_csv(d / "type_composition.csv")
    # ---- A and B per model
    perf, thr_rows = [], []
    for m in E.MODELS:
        te_i = np.concatenate([f["te_idx"] for f in data[m]]); s_te = np.concatenate([f["te_score"] for f in data[m]]); yy = y[te_i]; tt = typ[te_i]
        fold_of = np.concatenate([np.full(len(f["te_idx"]), k) for k, f in enumerate(data[m])])
        # thresholds per fold: global / per type / per type equal FAR
        pred = {"global_max_f1": np.zeros(len(yy), bool), "per_type_max_f1": np.zeros(len(yy), bool), "per_type_equal_FAR": np.zeros(len(yy), bool)}
        for k, f in enumerate(data[m]):
            ytr = y[f["tr_idx"]]; ttr = typ[f["tr_idx"]]; s_tr = f["inner_oof"]; sel = fold_of == k; thr_g = T.choose("max_f1", ytr, s_tr)
            far = ((s_tr >= thr_g) & (ytr == 0)).sum() / (ytr == 0).sum(); pred["global_max_f1"][sel] = s_te[sel] >= thr_g
            for t in TY:
                a = ttr == t; b = sel & (tt == t); thr_t = T.choose("max_f1", ytr[a], s_tr[a]); pred["per_type_max_f1"][b] = s_te[b] >= thr_t
                thr_e = float(np.quantile(s_tr[a & (ytr == 0)], 1 - far)); pred["per_type_equal_FAR"][b] = s_te[b] >= thr_e
        for t in TY:
            k_ = tt == t; mt = T.metrics(yy[k_], pred["global_max_f1"][k_]); lo, hi = _boot(lambda i: roc_auc_score(yy[k_][i], s_te[k_][i]) if 0 < yy[k_][i].sum() < len(i) else np.nan, int(k_.sum()), 500)
            perf.append({"model": m, "type": t, "n": int(k_.sum()), "failures": int(yy[k_].sum()), "failure_rate": float(yy[k_].mean()), "roc_auc": roc_auc_score(yy[k_], s_te[k_]), "roc_auc_ci": f"{lo:.3f}-{hi:.3f}",
                         "pr_auc": average_precision_score(yy[k_], s_te[k_]), **{x: mt[x] for x in ("precision", "recall", "f1", "fp", "fn", "false_alarm_rate")}})
        base_f1 = T.metrics(yy, pred["global_max_f1"])["f1"]; rng = np.random.default_rng(7); draws = [rng.integers(0, len(yy), len(yy)) for _ in range(1000)]
        for nm, p in pred.items():
            mt = T.metrics(yy, p); dd = np.array([T.metrics(yy[i], p[i])["f1"] - T.metrics(yy[i], pred["global_max_f1"][i])["f1"] for i in draws]) if nm != "global_max_f1" else np.zeros(1)
            thr_rows.append({"model": m, "variant": nm, **{x: mt[x] for x in ("tp", "fp", "fn", "precision", "recall", "f1", "false_alarm_rate")}, "d_f1_vs_global": mt["f1"] - base_f1,
                             "d_f1_lo": float(np.percentile(dd, 2.5)), "d_f1_hi": float(np.percentile(dd, 97.5)), "verdict": ("n/a (reference)" if nm == "global_max_f1" else ("supported" if np.percentile(dd, 2.5) > 0 else "not supported"))})
    pd.DataFrame(perf).to_csv(d / "type_performance.csv", index=False); pd.DataFrame(thr_rows).to_csv(d / "type_thresholds.csv", index=False)
    pd.set_option("display.width", 220); print(comp.to_string()); print(pd.DataFrame(perf).round(3).to_string(index=False)); print(pd.DataFrame(thr_rows).round(3).to_string(index=False))

def _type_pr(scores, typ, y):
    """Per-Type pooled PR-AUC/ROC over folds 0-4 (each DEV row once)."""
    ids = [i for i in scores if i < 5]; te = np.concatenate([scores[i][0] for i in ids]); s = np.concatenate([scores[i][1] for i in ids]); out = {}
    for t in TY:
        k = typ[te] == t; out[t] = (average_precision_score(y[te][k], s[k]), roc_auc_score(y[te][k], s[k]))
    return out

def part_CD(model):
    fs, params = E.config(model); fold_ids = set(range(5)) if model == "rrcf" else set(range(15)); params = E.RRCF_SCREEN if model == "rrcf" else params
    y = E.y_dev(); typ = _typ(); Xb = E.X_for(fs); Xt = np.column_stack([Xb, (typ == "M"), (typ == "H")]).astype(float); sc = E.scorer(model, params); rows = []
    base = E.cv_scores(model, Xb, fold_ids, params); with_type = E.cv_scores(model, Xt, fold_ids, params)
    sep = {}
    if model != "rrcf":
        for i, rep, tr, te in E.folds():
            if i not in fold_ids: continue
            s = np.full(len(te), np.nan)
            for t in TY:
                a = tr[typ[tr] == t]; b = typ[te] == t; s[b] = sc(Xb[a], y[a], Xb[te][b])
            sep[i] = (te, s)
    bt = E.fold_table(base); pr_base = _type_pr(base, typ, y)
    for variant, scores in (("type_as_input", with_type), ("separate_model_per_type", sep)):
        if not scores: continue
        t = E.fold_table(scores); d, tt, p = corrected_paired_t(t.pr_auc.to_numpy(), bt.pr_auc.to_numpy()); pr_v = _type_pr(scores, typ, y)
        rows.append({"model": model, "variant": variant, "base_set": fs, "folds": len(fold_ids), "base_pr_auc": bt.pr_auc.mean(), "variant_pr_auc": t.pr_auc.mean(), "gain": d, "p_raw": p, "base_roc": bt.roc_auc.mean(), "variant_roc": t.roc_auc.mean(),
                     **{f"prauc_{ty}_base": pr_base[ty][0] for ty in TY}, **{f"prauc_{ty}_variant": pr_v[ty][0] for ty in TY},
                     **{f"d_recall5_{x}": float(np.nanmean(t[f"recall5_{x}"]) - np.nanmean(bt[f"recall5_{x}"])) for x in E.TYPES}, "meets_rule": bool(d >= 0.01 and p < 0.05)})
    out = pd.DataFrame(rows); out.to_csv(E.RESULTS / "phase1" / f"type_variants_{model}.csv", index=False); pd.set_option("display.width", 250); print(out.round(4).to_string(index=False))

if __name__ == "__main__":
    part_ABE() if sys.argv[1] == "nested" else part_CD(sys.argv[1])
