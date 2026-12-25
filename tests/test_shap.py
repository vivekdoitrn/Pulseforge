import json

import numpy as np
import pandas as pd


def test_shap_outputs(pipeline):
    out = pipeline["out"]
    meta = json.loads((out / "rf_metrics.json").read_text())["shap"]
    assert meta["status"] == "ok"
    assert meta["failure_class_values_shape"] == [3000, 5]
    assert meta["raw_output_shape"] == [3000, 5, 2]
    assert meta["additivity_max_abs_error"] < 1e-6
    assert "not log-odds" in meta["unit"]
    vals = pd.read_csv(out / "rf_shap_values.csv")
    rf = pd.read_csv(out / "rf_results.csv")
    assert (vals["row_index"].to_numpy() == rf["row_index"].to_numpy()).all()
    total = vals.filter(like="shap_").drop(columns="shap_base_value").sum(axis=1) + vals["shap_base_value"]
    assert np.allclose(total, rf["rf_probability"], atol=1e-6)   # base + SHAP == RF failure probability
    summ = pd.read_csv(out / "rf_shap_summary.csv")
    from src.features import FEATURE_SETS
    from src import failure_model_rf
    assert set(summ["feature"]) == set(FEATURE_SETS[failure_model_rf.FEATURE_SET])   # Stage 5: the forest's actual inputs
    assert (summ["mean_abs_shap"] > 0).all()


def test_positive_class_is_failure(pipeline, split):
    """Failures must receive higher summed SHAP than normal rows (would be reversed for the wrong class)."""
    vals = pd.read_csv(pipeline["out"] / "rf_shap_values.csv")
    rf = pd.read_csv(pipeline["out"] / "rf_results.csv")
    s = vals.filter(like="shap_").drop(columns="shap_base_value").sum(axis=1)
    assert s[rf["actual_failure"] == 1].mean() > s[rf["actual_failure"] == 0].mean()
