"""STAGE 5 FINAL LOCKED EVALUATION, step 1 - the ONLY Stage 5 script that reads the locked rows.
Per model: (1) DEV out-of-fold scores (5 inner folds on all 7,000 DEV rows) for thresholds, (2) fit on all DEV rows (anomaly detectors:
normal rows only), score the locked rows ONCE. Configurations come from stage5/final_config.py (frozen beforehand).
Row orders follow make_split() exactly as Stage 4's final_scores.py (RRCF scores depend on query order).
Usage: python -m stage5.final5_scores MODEL"""
import sys, time, numpy as np
from stage4 import engine
from stage5 import scorers
from stage5.final_config import FINAL5
from stage5.screen import stage4_params
from src import features as F
from src.common import make_split

def main(model):
    cfg = FINAL5[model]; params = cfg["params"] or stage4_params(model); params = {k: v for k, v in params.items() if k != "score"}
    out = engine.CACHE / f"final5_{model}.npz"
    if out.exists(): print("exists", out); return
    dev = engine.load_dev().loc[make_split().X_train.index]
    Xd = F.build(dev, cfg["fs"]).to_numpy(); yd = dev["actual_failure"].to_numpy(); sc = scorers.get_scorer(model, params); t = time.time()
    oof = np.full(len(dev), np.nan)
    for a, b in engine.inner_folds(yd, Xd): oof[b] = sc(Xd[a], yd[a], Xd[b])
    locked = engine.load_locked().loc[make_split().X_test.index]       # <- the single Stage 5 read of the locked rows
    ls = sc(Xd, yd, F.build(locked, cfg["fs"]).to_numpy())
    np.savez_compressed(out, dev_row_index=dev["row_index"].to_numpy(), dev_oof=oof, locked_row_index=locked["row_index"].to_numpy(), locked_score=ls)
    print(model, cfg["fs"], f"done in {time.time()-t:.0f}s", flush=True)
if __name__ == "__main__": main(sys.argv[1])
