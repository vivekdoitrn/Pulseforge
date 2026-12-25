"""Phase 3 - RRCF step 1: per-tree score matrices (200 trees) for several tree sizes, cached, DEV folds only.
Different numbers of trees / aggregations are then derived offline from the same matrices, because tree t
always uses seed 42+t (so the first k trees ARE the k-tree forest). Usage: python -m stage4.phase3_rrcf_matrices SIZES MEASURE SCALER FOLDS"""
import sys, time, numpy as np
from stage4 import engine
from stage4.engine import FEATURES, CACHE
from src import anomaly_model_rrcf as m

def compute(size, measure, scaler, fold_ids, num_trees=200):
    dev = engine.load_dev(); X = dev[FEATURES].to_numpy(); y = dev["actual_failure"].to_numpy()
    d = CACHE / "rrcf_mat"; d.mkdir(parents=True, exist_ok=True)
    for i, rep, tr, te in engine.folds(dev):
        if i not in fold_ids: continue
        f = d / f"s{size}_{measure}_{scaler}_n{num_trees}_fold{i:02d}.npy"
        if f.exists(): continue
        t = time.time(); normal = X[tr][y[tr] == 0]
        np.save(f, m.score_matrix(normal, X[te], num_trees, size, scaler=scaler, measure=measure).astype(np.float32))
        print(f"size {size} {measure} {scaler} fold {i}: {time.time()-t:.0f}s", flush=True)

if __name__ == "__main__":
    sizes = [int(s) for s in sys.argv[1].split(",")]; measure, scaler = sys.argv[2], sys.argv[3]
    lo, _, hi = sys.argv[4].partition("-"); folds = set(range(int(lo), int(hi or lo) + 1))
    for s in sizes: compute(s, measure, scaler, folds)
