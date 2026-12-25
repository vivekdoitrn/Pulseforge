"""Check that the Stage 4 parameter-override edits did not change Stage 2/3 behaviour:
re-score the locked rows with each module's default settings and compare with the shipped Stage 2 outputs.
(This reads locked rows only to compare with a file that already exists; no tuning decision uses it.)"""
import time, numpy as np, pandas as pd
from src import anomaly_model_if as m_if, anomaly_model_eif as m_eif, anomaly_model_rrcf as m_rrcf
from src.common import make_split
s = make_split(); normal = s.X_train[s.y_train == 0].to_numpy(); q = s.X_test.to_numpy()
for key, mod in (("if", m_if), ("eif", m_eif), ("rrcf", m_rrcf)):
    t = time.time(); new = mod.score_fn(normal, q)
    old = pd.read_csv(f"outputs/{key}_results.csv")[f"{key}_score"].to_numpy()
    print(key, "max|diff| =", float(np.abs(new - old).max()), f"({time.time()-t:.0f}s)")
