"""NASA Milling labels. The dataset has no class label: 'worn' is DEFINED here from flank wear VB (mm), with the threshold declared in advance (0.3 mm; sensitivity 0.2 and 0.4).
'healthy' (used only to fit the anomaly detectors on early-life runs) is VB < 0.15 mm. Runs whose VB was not measured stay unlabelled (NaN): they are never interpolated or guessed,
and are excluded from fitting and from evaluation. Runs between 0.15 mm and the worn threshold are 'not yet worn' for evaluation but are never used to fit a detector."""
import numpy as np, pandas as pd
WORN_MM = 0.3; SENSITIVITY_MM = (0.2, 0.4); HEALTHY_MM = 0.15

def usable(meta: pd.DataFrame) -> np.ndarray: return meta.VB.notna().to_numpy()
def worn(meta: pd.DataFrame, thr: float = WORN_MM) -> np.ndarray:
    """1 = VB >= thr, 0 = VB < thr, NaN = VB not measured."""
    v = meta.VB.to_numpy(float); return np.where(np.isnan(v), np.nan, (v >= thr).astype(float))
def healthy(meta: pd.DataFrame, thr: float = HEALTHY_MM) -> np.ndarray:
    v = meta.VB.to_numpy(float); return (~np.isnan(v)) & (v < thr)
def summary(meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c, g in meta.groupby("case"):
        rows.append({"case": c, "material": int(g.material.iloc[0]), "runs": len(g), "runs_with_VB": int(g.VB.notna().sum()), "max_VB": g.VB.max(), "healthy_runs": int(healthy(g).sum()),
                     **{f"worn_runs_{t}": int(np.nansum(worn(g, t))) for t in (SENSITIVITY_MM[0], WORN_MM, SENSITIVITY_MM[1])}})
    return pd.DataFrame(rows)
