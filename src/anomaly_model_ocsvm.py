"""Research model: One-Class SVM (OCSVM) - an independent anomaly detector (Stage 5, not in the default pipeline).

Learns a boundary around the NORMAL training rows (RBF kernel) and scores how far outside it a row lies. Fitted on normal
rows only; uses no other model. (Labels still choose the normal rows and the threshold: semi-supervised.)
"""
from __future__ import annotations
from pathlib import Path
from sklearn.svm import OneClassSVM
from src.common import with_feature_set, DEFAULT_OUTPUT_DIR, make_split, new_run_id, run_anomaly_model, scale_on_normal

KEY = "ocsvm"
BASELINE_PARAMS = {"nu": 0.05, "gamma": "scale", "kernel": "rbf", "scaler": "standard"}
# Stage 5: model inputs. Stage 4 and earlier used "F0_original" (the five raw sensors). The Stage 5 choice was made on DEV folds only
# (see stage5/results and the Stage 5 report); run_pipeline.py --config tuned|baseline switches back to the raw sensors.
FEATURE_SET = "F8_derived_only"
STAGE4_FEATURE_SET = "F0_original"
PARAMS = {"nu": 0.005, "gamma": 0.01, "kernel": "rbf", "scaler": "standard"}   # best DEV grid cell (Stage 5); BASELINE_PARAMS = untuned defaults


def score_fn(normal, query, params=None):
    params = dict(PARAMS if params is None else params); scaler = params.pop("scaler", "standard")
    normal_s, query_s = scale_on_normal(normal, query, kind=scaler)
    model = OneClassSVM(**params).fit(normal_s)
    return -model.decision_function(query_s)   # sklearn: higher decision = more normal; flip so higher = more anomalous


def run(split=None, output_dir: Path | None = None, run_id: str | None = None) -> dict:
    return run_anomaly_model(key=KEY, display_name="One-Class SVM (OCSVM)", algorithm="One-Class SVM",
                             library="scikit-learn OneClassSVM", params=PARAMS, score_fn=score_fn,
                             split=with_feature_set(split or make_split(), FEATURE_SET), output_dir=output_dir or DEFAULT_OUTPUT_DIR, run_id=run_id or new_run_id())
