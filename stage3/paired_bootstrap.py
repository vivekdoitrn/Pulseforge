"""Paired bootstrap over the SAME 3,000 test rows: how often is model A's F1 > model B's F1? (no retraining)"""
import json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
t = pd.read_csv(ROOT / "stage3/baseline_outputs/consolidated_results.csv"); t = t[t.split == "test"]
y = t.actual_failure.to_numpy(); P = {k: t[f"{k}_prediction"].astype(int).to_numpy() for k in ("if", "eif", "rrcf", "rf")}
def f1(yt, p):
    tp = ((p == 1) & (yt == 1)).sum(); fp = ((p == 1) & (yt == 0)).sum(); fn = ((p == 0) & (yt == 1)).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
rng = np.random.default_rng(0); idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
out = {}
for a, b in [("rrcf", "eif"), ("rrcf", "if"), ("eif", "if"), ("rf", "rrcf")]:
    d = np.array([f1(y[i], P[a][i]) - f1(y[i], P[b][i]) for i in idx])
    out[f"{a} minus {b}"] = {"mean_f1_diff": round(float(d.mean()), 3), "ci95": np.percentile(d, [2.5, 97.5]).round(3).tolist(), "share_of_resamples_a_better": round(float((d > 0).mean()), 3)}
(ROOT / "stage3/analysis/paired_bootstrap.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1))
