"""Stage 5: how do the five label interpretations (L0-L4) change results? DEV folds only; the dataset file is never changed.
Training uses the variant (rows dropped by a variant are not used for fitting; anomaly detectors fit on that variant's normal rows).
Scoring: (A) ORIGINAL labels on all held-out rows (common yardstick); (B) the variant's own labels on its kept held-out rows.
Usage: python -m stage5.label_study MODEL"""
import json, sys, numpy as np
from stage4 import engine as e4
from stage5 import engine5 as E, scorers
from stage5.screen import stage4_params, RRCF_SCREEN

CFG = {"rf": ("F8_derived_only", None, range(15)), "if": ("F8_derived_only", None, range(15)), "eif": ("F7_core3_noabs", {**stage4_params("eif"), "ndim": 2, "sample_size": 4096, "prob_pick_avg_gain": 0.5, "ntrees": 300}, range(15)),
       "rrcf": ("F8_derived_only", RRCF_SCREEN, range(5))}

def main(model):
    fs, params, fids = CFG[model]; params = params or stage4_params(model)
    X = E.X_for(fs); dev = E.dev(); y0 = E.y_dev(); sc = scorers.get_scorer(model, params); out = {}
    for name, (y, keep) in e4.label_variants(dev).items():
        A, B = [], []
        for i, rep, tr, te in E.folds():
            if i not in fids: continue
            trk = tr[keep[tr]]; s = sc(X[trk], y[trk], X[te])
            A.append(e4.metric_row(y0[te], s)); kt = keep[te]
            B.append(e4.metric_row(y[te][kt], s[kt]))
        out[name] = {"A_original_labels": {k: float(np.mean([r[k] for r in A])) for k in A[0]}, "B_own_labels": {k: float(np.mean([r[k] for r in B])) for k in B[0]},
                     "A_pr_auc_per_fold": [r["pr_auc"] for r in A]}
        print(model, name, f"A PR {out[name]['A_original_labels']['pr_auc']:.3f}  B PR {out[name]['B_own_labels']['pr_auc']:.3f}", flush=True)
    (E.RESULTS / f"label_study_{model}.json").write_text(json.dumps({"model": model, "fs": fs, "params": params, "variants": out}, indent=1, default=str))
if __name__ == "__main__": main(sys.argv[1])
