"""Model 1: Isolation Forest (IF) - independent anomaly detector.

Standard Isolation Forest from scikit-learn: random axis-parallel splits, one sensor per split.
It learns what NORMAL rows look like (it is trained on non-failure training rows only) and gives
every row an anomaly score. It never sees failure labels and does not use any other model.

Run alone:  python -m src.anomaly_model_if
"""
from __future__ import annotations

from pathlib import Path

from sklearn.ensemble import IsolationForest

from src.common import (with_feature_set, DEFAULT_OUTPUT_DIR, RANDOM_STATE, make_split, new_run_id,
                        run_anomaly_model, scale_on_normal)

KEY = "if"
# Stage 2/3 settings. Kept unchanged so the Stage 3 baseline can always be re-run (`BASELINE_PARAMS`).
BASELINE_PARAMS = {"n_estimators": 200, "max_samples": 256, "contamination": "auto", "random_state": RANDOM_STATE}
# Stage 4 selection (development-fold search, confirmed on the locked rows; see stage4/ and the Stage 4 report).
# max_samples=6000 is larger than the ~5,400 normal rows in a training part, so every tree sees all normal rows
# (scikit-learn uses min(max_samples, rows)); max_features=0.4 means each tree splits on 2 of the 5 sensors.
# Stage 5: model inputs. Stage 4 and earlier used "F0_original" (the five raw sensors). The Stage 5 choice was made on DEV folds only
# (see stage5/results and the Stage 5 report); run_pipeline.py --config tuned|baseline switches back to the raw sensors.
FEATURE_SET = "F8_derived_only"
STAGE4_FEATURE_SET = "F0_original"
PARAMS = {"n_estimators": 200, "max_samples": 6000, "contamination": "auto", "max_features": 0.4,
          "bootstrap": False, "random_state": RANDOM_STATE}
# contamination="auto": scikit-learn's `contamination` only moves an internal cut-off computed from
# the TRAINING scores (which here are all normal rows), so it cannot represent the real failure
# rate. We ignore that cut-off and choose our own threshold from cross-validated training scores.


STAGE4_PARAMS = dict(PARAMS)   # the Stage 4 selection, kept so `--config tuned` reproduces Stage 4 exactly

def score_fn(normal, query, params=None):
    params = PARAMS if params is None else params
    params = dict(params); scaler = params.pop("scaler", "standard")   # optional Stage 5 key; default = Stage 2-4 behaviour
    normal_s, query_s = scale_on_normal(normal, query, kind=scaler)
    model = IsolationForest(**params, n_jobs=1).fit(normal_s)
    return -model.score_samples(query_s)  # sklearn: lower = more abnormal; flip so higher = more anomalous


def run(split=None, output_dir: Path | None = None, run_id: str | None = None) -> dict:
    return run_anomaly_model(
        key=KEY, display_name="Isolation Forest (IF)", algorithm="Isolation Forest",
        library="scikit-learn IsolationForest", params=PARAMS, score_fn=score_fn,
        split=with_feature_set(split or make_split(), FEATURE_SET), output_dir=output_dir or DEFAULT_OUTPUT_DIR,
        run_id=run_id or new_run_id(),
    )


if __name__ == "__main__":
    import json
    print(json.dumps(run()["metrics"]["test_metrics"], indent=2))
