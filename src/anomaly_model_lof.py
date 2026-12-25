"""Research model: Local Outlier Factor (LOF) - an independent anomaly detector (Stage 5, not in the default pipeline).

LOF compares how crowded the neighbourhood of a row is with the neighbourhoods of its nearest normal rows.
Fitted on NORMAL training rows only (novelty mode), scores new rows. It never sees failure rows while fitting and uses
no other model. (Labels still choose the normal rows and the threshold: semi-supervised, like IF/EIF/RRCF.)
"""
from __future__ import annotations
from pathlib import Path
from sklearn.neighbors import LocalOutlierFactor
from src.common import with_feature_set, DEFAULT_OUTPUT_DIR, make_split, new_run_id, run_anomaly_model, scale_on_normal

KEY = "lof"
BASELINE_PARAMS = {"n_neighbors": 50, "scaler": "standard"}
# Stage 5: model inputs. Stage 4 and earlier used "F0_original" (the five raw sensors). The Stage 5 choice was made on DEV folds only
# (see stage5/results and the Stage 5 report); run_pipeline.py --config tuned|baseline switches back to the raw sensors.
FEATURE_SET = "F8_derived_only"
STAGE4_FEATURE_SET = "F0_original"
PARAMS = {"n_neighbors": 50, "scaler": "quantile", "metric": "euclidean"}   # best DEV grid cell (Stage 5); BASELINE_PARAMS = untuned defaults


def score_fn(normal, query, params=None):
    params = dict(PARAMS if params is None else params); scaler = params.pop("scaler", "standard")
    normal_s, query_s = scale_on_normal(normal, query, kind=scaler)
    model = LocalOutlierFactor(novelty=True, n_jobs=1, **params).fit(normal_s)
    return -model.score_samples(query_s)   # sklearn: lower = more abnormal; flip so higher = more anomalous


def run(split=None, output_dir: Path | None = None, run_id: str | None = None) -> dict:
    return run_anomaly_model(key=KEY, display_name="Local Outlier Factor (LOF)", algorithm="Local Outlier Factor",
                             library="scikit-learn LocalOutlierFactor(novelty=True)", params=PARAMS, score_fn=score_fn,
                             split=with_feature_set(split or make_split(), FEATURE_SET), output_dir=output_dir or DEFAULT_OUTPUT_DIR, run_id=run_id or new_run_id())
