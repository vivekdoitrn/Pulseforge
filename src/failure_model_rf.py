"""Model 4: Random Forest (RF) - independent supervised failure classifier, plus SHAP.

Uses ONLY the five original sensor columns (AirTemp, ProcessTemp, RotSpeed, Torque, ToolWear).
It never reads Isolation Forest, EIF or RRCF output, and does not import their modules.

Evaluation (fixes the Stage 1 leakage):
  * Train rows only are used to fit the model and to choose the decision threshold.
  * Threshold: 5-fold cross-validation on the training rows gives an out-of-fold failure
    probability for each training row; the threshold with the best F1 on those is kept.
  * The test rows are scored once, with the final model, and metrics are computed once.

"Probability" note: the Stage 2/3 baseline forest used class_weight="balanced", so its output was a class-weighted
vote share that over-stated the failure rate. The Stage 4 forest is unweighted; its probabilities are close to
calibrated (see the Stage 4 report, calibration section), but they remain a model output, not a guarantee.

SHAP (after the model results are saved): see `explain_with_shap`.
Run alone:  python -m src.failure_model_rf
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict

from src.common import (with_feature_set, DEFAULT_OUTPUT_DIR, FEATURES, RANDOM_STATE, PulseForgeError, binary_metrics,
                        cv_splitter, make_split, new_run_id, package_versions, remove_stale_outputs,
                        select_threshold_max_f1, write_json)

KEY = "rf"
# Stage 2/3 settings. Kept unchanged so the Stage 3 baseline can always be re-run (`BASELINE_PARAMS`).
BASELINE_PARAMS = {"n_estimators": 200, "class_weight": "balanced", "random_state": RANDOM_STATE}
# Stage 4 selection (development-fold search, confirmed on the locked rows; see stage4/ and the Stage 4 report).
# No class weighting: on this data it did not help PR-AUC, and the probabilities come out close to calibrated.
# Stage 5: model inputs. Stage 4 and earlier used "F0_original" (the five raw sensors). The Stage 5 choice was made on DEV folds only
# (see stage5/results and the Stage 5 report); run_pipeline.py --config tuned|baseline switches back to the raw sensors.
FEATURE_SET = "F8_derived_only"
STAGE4_FEATURE_SET = "F0_original"
PARAMS = {"n_estimators": 500, "max_depth": 12, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": 4,
          "class_weight": None, "random_state": RANDOM_STATE}


STAGE4_PARAMS = dict(PARAMS)   # the Stage 4 selection, kept so `--config tuned` reproduces Stage 4 exactly

def _new_forest(params=None) -> RandomForestClassifier:
    return RandomForestClassifier(**(PARAMS if params is None else params), n_jobs=-1)


def run(split=None, output_dir: Path | None = None, run_id: str | None = None, with_shap: bool = True) -> dict:
    started = time.time()
    split = with_feature_set(split or make_split(), FEATURE_SET)
    FEATURES = list(split.X_train.columns)   # the model inputs of this run (F-set columns; see src/features.py)
    output_dir = Path(output_dir or DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_id or new_run_id()
    remove_stale_outputs(output_dir, KEY)

    X_train, y_train = split.X_train, split.y_train
    from src.features import FEATURE_SETS
    if list(X_train.columns) != FEATURE_SETS[FEATURE_SET]:  # guard: only row-wise functions of the five sensors may be model inputs
        raise PulseForgeError(f"RF inputs must be exactly {FEATURE_SETS[FEATURE_SET]}, got {list(X_train.columns)}")

    # 1. threshold from cross-validated TRAINING probabilities
    oof = cross_val_predict(_new_forest(), X_train, y_train, cv=cv_splitter(), method="predict_proba")[:, 1]
    threshold, _ = select_threshold_max_f1(y_train, oof)
    selection_metrics = binary_metrics(y_train, (oof >= threshold).astype(int), oof)

    # 2. final model on all training rows, test rows scored once
    forest = _new_forest().fit(X_train, y_train)
    pos = int(np.flatnonzero(forest.classes_ == 1)[0])  # column of the failure class (not hard-coded)
    proba = forest.predict_proba(split.X_test)[:, pos]
    pred = (proba >= threshold).astype(int)

    test_metrics = binary_metrics(split.y_test, pred, proba)
    test_metrics_at_half = binary_metrics(split.y_test, (proba >= 0.5).astype(int), proba)

    pd.DataFrame({
        "row_index": split.test_index,
        "UDI": split.df.loc[split.test_index, "UDI"].to_numpy(),
        "actual_failure": split.y_test.to_numpy(),
        "rf_probability": proba,
        "rf_prediction": pred,
    }).to_csv(output_dir / "rf_results.csv", index=False)

    info = {
        "model_key": KEY, "model": "Random Forest (RF)", "task": "failure classification",
        "algorithm": "Random Forest classifier", "library": "scikit-learn RandomForestClassifier",
        "run_id": run_id, "params": PARAMS, "features": FEATURES,
        "trained_on": "all training rows with failure labels; inputs are the five sensor columns only",
        "score_meaning": "rf_probability = share of trees voting for failure (class_weight=None in the Stage 4 setting)",
        "prediction_meaning": "1 = predicted failure (probability >= threshold), 0 = predicted no failure",
        "threshold": {
            "value": threshold,
            "method": "best F1 on 5-fold out-of-fold probabilities of the TRAINING rows (test set not used)",
            "selection_metrics_optimistic": selection_metrics,
        },
        "n_train_rows": int(len(X_train)), "n_test_rows": int(len(split.X_test)),
        "test_metrics": test_metrics,
        "test_metrics_at_threshold_0.5": test_metrics_at_half,
        "mean_test_probability": float(proba.mean()),
        "versions": package_versions(),
    }
    status, shap_info = "ok", {"status": "skipped"}
    if with_shap:
        try:
            shap_info = explain_with_shap(forest, split, proba, output_dir)
        except Exception as exc:  # RF results are already safe on disk; report SHAP separately
            status = "partial"
            shap_info = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    info["shap"] = shap_info
    info["seconds"] = round(time.time() - started, 1)
    write_json(output_dir / "rf_metrics.json", info)
    result = {"status": status, "metrics": info}
    if status == "partial":
        result["error"] = f"RF results saved, but SHAP failed: {shap_info['error']}"
    return result


def explain_with_shap(forest, split, proba, output_dir: Path) -> dict:
    """SHAP values for the FAILURE class of the Random Forest, on the test rows.

    Configuration: shap.TreeExplainer(forest) with its defaults (tree_path_dependent, model_output
    "raw"). For a scikit-learn Random Forest, raw output is the predicted class probability, so
    the SHAP values are in PROBABILITY units (change in the forest's failure probability), NOT log-odds.
    Verified every run: base value + sum of a row's SHAP values == the forest's probability.

    The base value is about 0.50, not 3.4 %, because class_weight="balanced" makes the explainer's
    reference population class-balanced. Contributions are relative to that base.
    """
    FEATURES = list(split.X_test.columns)   # the inputs this forest was trained on (Stage 5: may be engineered columns)
    import shap  # imported here: a missing package fails SHAP only, not the forest

    X_test = split.X_test
    explainer = shap.TreeExplainer(forest)
    raw = explainer.shap_values(X_test)

    pos = int(np.flatnonzero(forest.classes_ == 1)[0])
    if isinstance(raw, list):                       # older SHAP: list of one array per class
        raw_shape = [np.asarray(a).shape for a in raw]
        values = np.asarray(raw[pos])
    else:                                           # SHAP >= 0.45: one array (rows, features, classes)
        raw = np.asarray(raw)
        raw_shape = raw.shape
        if raw.ndim != 3:
            raise PulseForgeError(f"Unexpected SHAP output shape {raw.shape}; expected (rows, features, classes).")
        values = raw[:, :, pos]
    if values.shape != (len(X_test), len(FEATURES)):
        raise PulseForgeError(f"SHAP values for the failure class have shape {values.shape}, "
                              f"expected {(len(X_test), len(FEATURES))}.")

    base = float(np.atleast_1d(explainer.expected_value)[pos])
    max_err = float(np.abs(base + values.sum(axis=1) - proba).max())
    if max_err > 1e-6:
        raise PulseForgeError(f"SHAP additivity check failed (max error {max_err:.2e}); values are not "
                              "on the forest's probability scale.")

    table = pd.DataFrame(values, columns=[f"shap_{f}" for f in FEATURES])
    table.insert(0, "UDI", split.df.loc[split.test_index, "UDI"].to_numpy())
    table.insert(0, "row_index", split.test_index)
    table["shap_base_value"] = base
    table.to_csv(output_dir / "rf_shap_values.csv", index=False)

    summary = pd.DataFrame({
        "feature": FEATURES,
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "mean_shap": values.mean(axis=0),
        "rf_impurity_importance": forest.feature_importances_,
    }).sort_values("mean_abs_shap", ascending=False)
    summary["rank"] = np.arange(1, len(summary) + 1)
    summary.to_csv(output_dir / "rf_shap_summary.csv", index=False)

    meta = {
        "status": "ok",
        "shap_version": package_versions()["shap"],
        "explainer": "shap.TreeExplainer(forest) with defaults (feature_perturbation=tree_path_dependent, model_output=raw)",
        "raw_output_shape": raw_shape,
        "failure_class_column": pos,
        "failure_class_values_shape": list(values.shape),
        "unit": "probability (change in the Random Forest's predicted failure probability, 0 to 1 scale); not log-odds",
        "base_value": base,
        "base_value_note": "The base value is the explainer's reference prediction (the forest's average output over its "
                           "training paths). With class_weight='balanced' (Stage 2/3) it was about 0.50; the Stage 4 forest is "
                           "unweighted, so it is close to the real failure rate.",
        "additivity_max_abs_error": max_err,
        "n_rows_explained": int(len(values)),
    }
    return meta


if __name__ == "__main__":
    import json
    print(json.dumps(run()["metrics"]["test_metrics"], indent=2))
