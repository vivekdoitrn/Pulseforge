"""Phase 3 - RRCF step 2: derive (tree_size, num_trees, aggregation, measure, scaler) results offline from cached
per-tree matrices. Usage: python -m stage4.phase3_rrcf_analyze FOLDS   (e.g. 0-4 or 0-14). Writes results/search_rrcf_matrix_<folds>.csv"""
import sys, glob, re, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from stage4 import engine

AGG = {"mean": lambda m: m.mean(0), "median": lambda m: np.median(m, 0), "p75": lambda m: np.percentile(m, 75, axis=0),
       "p90": lambda m: np.percentile(m, 90, axis=0), "max": lambda m: m.max(0), "mean_log": lambda m: np.log1p(m).mean(0)}

def main(folds):
    dev = engine.load_dev(); y = dev["actual_failure"].to_numpy(); fl = {i: te for i, _, _, te in engine.folds(dev)}
    rows = []
    cfgs = sorted({re.search(r"s(\d+)_(\w+?)_(\w+?)_n200", p).groups() for p in glob.glob(str(engine.CACHE / "rrcf_mat" / "*_fold00.npy"))})
    for size, measure, scaler in cfgs:
        mats = {i: np.load(engine.CACHE / "rrcf_mat" / f"s{size}_{measure}_{scaler}_n200_fold{i:02d}.npy") for i in folds
                if (engine.CACHE / "rrcf_mat" / f"s{size}_{measure}_{scaler}_n200_fold{i:02d}.npy").exists()}
        if len(mats) < len(folds): continue
        for nt in (25, 50, 100, 200):
            for an, af in AGG.items():
                pa = [average_precision_score(y[fl[i]], af(mats[i][:nt])) for i in folds]
                rows.append({"tree_size": int(size), "measure": measure, "scaler": scaler, "num_trees": nt, "aggregation": an,
                             "pr_auc_mean": np.mean(pa), "pr_auc_std": np.std(pa, ddof=1), "n_folds": len(folds)})
    df = pd.DataFrame(rows).sort_values("pr_auc_mean", ascending=False)
    lo, hi = min(folds), max(folds); df.to_csv(engine.RESULTS / f"search_rrcf_matrix_folds{lo}-{hi}.csv", index=False)
    print(df.head(25).round(4).to_string(index=False))
    print("baseline-equivalent:", df[(df.tree_size == 128) & (df.num_trees == 50) & (df.aggregation == "mean") & (df.measure == "codisp") & (df.scaler == "standard")].round(4).to_dict("records"))

if __name__ == "__main__":
    lo, _, hi = sys.argv[1].partition("-"); main(list(range(int(lo), int(hi or lo) + 1)))
