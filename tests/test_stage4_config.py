"""Stage 4: the Stage 2/3 settings stay available and selectable; the tuned settings are the defaults."""
import importlib
import pytest

EXPECTED_BASELINE = {
    "src.anomaly_model_if": {"n_estimators": 200, "max_samples": 256, "contamination": "auto", "random_state": 42},
    "src.anomaly_model_eif": {"ntrees": 200, "sample_size": 256, "ndim": 5, "ntry": 1, "coefs": "normal",
                              "prob_pick_avg_gain": 0, "prob_pick_pooled_gain": 0, "random_seed": 42},
    "src.anomaly_model_rrcf": {"num_trees": 50, "tree_size": 128, "random_state": 42, "score": "mean CoDisp over all trees"},
    "src.failure_model_rf": {"n_estimators": 200, "class_weight": "balanced", "random_state": 42},
}

@pytest.mark.parametrize("module", EXPECTED_BASELINE)
def test_baseline_params_unchanged_and_tuned_differ(module):
    m = importlib.import_module(module)
    assert m.BASELINE_PARAMS == EXPECTED_BASELINE[module]
    assert m.PARAMS != m.BASELINE_PARAMS            # Stage 4 defaults are the tuned settings

def test_raw_sensor_columns_unchanged():   # Stage 4 asserted 'no feature engineering'; Stage 5 adds src/features.py but never changes the raw columns
    from src.common import FEATURES
    assert FEATURES == ["AirTemp", "ProcessTemp", "RotSpeed", "Torque", "ToolWear"]

def test_apply_config_baseline_switches_all_models():
    import run_pipeline
    mods = {k: importlib.import_module(run_pipeline.MODELS[k]["module"]) for k in run_pipeline.ORDER}
    saved = {k: (dict(m.PARAMS), m.FEATURE_SET) for k, m in mods.items()}
    try:
        run_pipeline.apply_config("baseline")
        for k, m in mods.items():
            assert m.PARAMS == m.BASELINE_PARAMS and m.FEATURE_SET == "F0_original"
        run_pipeline.apply_config("tuned")
        for k, m in mods.items():
            assert m.PARAMS == m.STAGE4_PARAMS and m.FEATURE_SET == "F0_original"
    finally:
        for k, (params, fs) in saved.items():
            mods[k].PARAMS = params; mods[k].FEATURE_SET = fs

def test_rrcf_default_scoring_unchanged_by_refactor():
    """score_matrix + mean must equal the Stage 2 per-tree mean (tiny data, 3 trees)."""
    import numpy as np
    from src import anomaly_model_rrcf as r
    rng = np.random.default_rng(0); normal = rng.normal(size=(300, 5)); q = rng.normal(size=(20, 5))
    a = r.score_fn(normal, q, {"num_trees": 3, "tree_size": 32, "random_state": 42})
    b = r.score_matrix(normal, q, 3, 32, n_jobs=1).mean(axis=0)
    assert np.allclose(a, b)
