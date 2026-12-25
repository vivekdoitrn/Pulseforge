"""FINAL LOCKED EVALUATION, step 1 - the ONLY script that reads the locked rows.

For one model and one configuration ("baseline" = Stage 2/3 settings, "tuned" = Stage 4 selection):
  1. DEV out-of-fold scores: 5-fold CV on the 7,000 DEV rows (same folds as Stage 2/3: StratifiedKFold(5, shuffle, 42));
     thresholds / calibrators are later learned from these.
  2. Final model fitted on ALL DEV rows (anomaly detectors: normal DEV rows only), locked rows scored once.
The configuration was fixed BEFORE this script was run; nothing here feeds back into any choice.
Usage: python -m stage4.final_scores MODEL CONFIG     (CONFIG = baseline | tuned)
"""
import json, sys, time
import numpy as np
from stage4 import engine, run_cv
from stage4.engine import FEATURES
from src.common import make_split

def main(model, config):
    # DEV rows in the SAME ORDER the Stage 2/3 code used for its training rows (make_split().X_train), so that the
    # inner folds and tree sampling are identical and the Stage 3 baseline is reproduced exactly (checked in final_analysis).
    dev = engine.load_dev().loc[make_split().X_train.index]; Xd = dev[FEATURES].to_numpy(); yd = dev["actual_failure"].to_numpy()
    params = None if config == "baseline" else json.load(open(engine.RESULTS / "best_configs.json"))[model]["params"]
    out = engine.CACHE / f"final_{config}_{model}.npz"
    if out.exists(): print("exists", out); return
    scorer = run_cv.get_scorer(model, params); t = time.time()
    oof = np.full(len(dev), np.nan)
    for a, b in engine.inner_folds(yd, Xd):
        oof[b] = scorer(Xd[a], yd[a], Xd[b])
    # locked rows in the Stage 2/3 test order too (RRCF's random cuts depend on the order in which query rows are inserted)
    locked = engine.load_locked().loc[make_split().X_test.index]   # <- the single read of the locked rows
    locked_score = scorer(Xd, yd, locked[FEATURES].to_numpy())
    np.savez_compressed(out, dev_row_index=dev["row_index"].to_numpy(), dev_oof=oof,
                        locked_row_index=locked["row_index"].to_numpy(), locked_score=locked_score)
    print(model, config, f"done in {time.time()-t:.0f}s", flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
