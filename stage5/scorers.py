"""Scorer factory for Stage 5: Stage 4's four models (reused unchanged) plus the two research detectors."""
from stage4 import run_cv as _rc

def get_scorer(model, params=None):
    if model == "lof":
        from src import anomaly_model_lof as m
        return lambda Xf, yf, Xq: m.score_fn(Xf[yf == 0], Xq, params or m.BASELINE_PARAMS)
    if model == "ocsvm":
        from src import anomaly_model_ocsvm as m
        return lambda Xf, yf, Xq: m.score_fn(Xf[yf == 0], Xq, params or m.BASELINE_PARAMS)
    return _rc.get_scorer(model, params)

resample_training = _rc.resample_training
