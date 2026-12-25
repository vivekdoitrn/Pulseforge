"""Phases 4-6 on the DEV folds for one cache tag: python -m stage4.phase456_dev TAG
Writes stage4/results/phase4_ops_<tag>.csv, phase5_types_<tag>.csv, phase6_calibration_<tag>.csv (RF only)."""
import sys, numpy as np, pandas as pd
from stage4 import engine, run_cv, analysis as an

MODELS = ["if", "eif", "rrcf", "rf"]

def main(tag, models=MODELS):
    dev = engine.load_dev(); y = dev["actual_failure"].to_numpy()
    flags = engine.load_type_flags().loc[dev.index]
    ops, types, cal = [], [], []
    for m in models:
        for i, d in enumerate(run_cv.load(m, tag)):
            tr, te = d["train_pos"], d["test_pos"]; ytr, yte = y[tr], y[te]; so, st = d["inner_oof"], d["test_score"]
            kinds = an.OPERATING_POINTS + (["threshold_0.5"] if m == "rf" else [])
            for k in kinds:
                thr = 0.5 if k == "threshold_0.5" else an.choose_threshold(k, ytr, so)
                mt = an.op_metrics(yte, st, thr)
                if mt is None: ops.append({"model": m, "tag": tag, "fold": i, "op": k, "attainable": False}); continue
                ops.append({"model": m, "tag": tag, "fold": i, "op": k, "attainable": True, "threshold": thr,
                            **{x: mt[x] for x in ("precision", "recall", "f1", "tp", "fp", "fn", "tn", "n_flagged")}})
                if k in ("max_f1", "budget_5pct"):
                    pred = (st >= thr).astype(int)
                    for t, (hit, n) in an.per_type_recall(flags.iloc[te], pred).items():
                        types.append({"model": m, "tag": tag, "fold": i, "repeat": i // engine.N_SPLITS, "op": k, "type": t, "detected": hit, "n": n})
            if m == "rf":
                row = {"fold": i}
                for name, p in (("raw", st),) + tuple((c, an.fit_calibrator(c, so, ytr)(st)) for c in ("platt", "isotonic")):
                    cal.append({"tag": tag, "fold": i, "method": name, **an.calib_metrics(yte, p)})
    pd.DataFrame(ops).to_csv(engine.RESULTS / f"phase4_ops_{tag}.csv", index=False)
    pd.DataFrame(types).to_csv(engine.RESULTS / f"phase5_types_{tag}.csv", index=False)
    if cal: pd.DataFrame(cal).to_csv(engine.RESULTS / f"phase6_calibration_{tag}.csv", index=False)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(",") if len(sys.argv) > 2 else MODELS)
