"""Summarise the model-seed stability check (baseline settings, 5 seeds, folds 0-4)."""
import numpy as np, pandas as pd
from stage4 import engine, run_cv
from sklearn.metrics import average_precision_score
dev = engine.load_dev(); y = dev["actual_failure"].to_numpy(); rows = []
for m in ["if", "eif", "rrcf", "rf"]:
    per_seed = []
    for s in range(1, 6):
        d = run_cv.CACHE / f"seed{s}_{m}"
        per_seed.append(np.mean([average_precision_score(y[z["test_pos"]], z["test_score"]) for z in
                                 (dict(np.load(d / f"fold{i:02d}.npz")) for i in range(5))]))
    base = run_cv.load(m, "baseline")[:5]
    b = np.mean([average_precision_score(y[z["test_pos"]], z["test_score"]) for z in base])
    rows.append({"model": m, "baseline_seed42_pr_auc": b, "seeds_mean": np.mean(per_seed), "seeds_std": np.std(per_seed, ddof=1),
                 "seeds_min": min(per_seed), "seeds_max": max(per_seed)})
df = pd.DataFrame(rows); df.to_csv(engine.RESULTS / "phase1_seed_stability.csv", index=False); print(df.round(4).to_string(index=False))
