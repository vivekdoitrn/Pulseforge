import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

KEYS = {"if": ("if_score", "if_prediction"), "eif": ("eif_score", "eif_prediction"),
        "rrcf": ("rrcf_score", "rrcf_prediction"), "rf": ("rf_probability", "rf_prediction")}


def test_rows_align_with_original_csv(pipeline, split):
    from src.common import DATASET_PATH
    raw = pd.read_csv(DATASET_PATH)
    # independent re-computation of the split straight from the raw csv
    _, test_idx = train_test_split(np.arange(len(raw)), test_size=0.3, stratify=raw["Machine failure"], random_state=42)
    for key in KEYS:
        part = pd.read_csv(pipeline["out"] / f"{key}_results.csv")
        assert sorted(part["row_index"]) == sorted(test_idx.tolist()), key
        assert (raw.loc[part["row_index"], "UDI"].to_numpy() == part["UDI"].to_numpy()).all(), key
        assert (raw.loc[part["row_index"], "Machine failure"].to_numpy() == part["actual_failure"].to_numpy()).all(), key


def test_consolidated_file_values_and_missing_not_zero(pipeline, split):
    c = pipeline["consolidated"]
    assert len(c) == 10000 and c["row_index"].is_unique
    assert (c["split"] == "test").sum() == 3000
    for key, (score, pred) in KEYS.items():
        part = pd.read_csv(pipeline["out"] / f"{key}_results.csv").set_index("row_index")
        t = c[c["split"] == "test"].set_index("row_index")
        assert np.allclose(t.loc[part.index, score], part[score])
        assert (t.loc[part.index, pred].astype(int) == part[pred]).all()
        # training rows have NO predictions (empty), never 0
        assert c.loc[c["split"] == "train", [score, pred]].isna().all().all(), key


def test_prediction_equals_score_vs_saved_threshold_and_metrics_recompute(pipeline):
    for key, (score, pred) in KEYS.items():
        part = pd.read_csv(pipeline["out"] / f"{key}_results.csv")
        info = json.loads((pipeline["out"] / f"{key}_metrics.json").read_text())
        thr = info["threshold"]["value"]
        assert ((part[score] >= thr).astype(int) == part[pred]).all(), key
        y, p, s = part["actual_failure"], part[pred], part[score]
        tn, fp, fn, tp = confusion_matrix(y, p).ravel()
        m = info["test_metrics"]
        assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (tn, fp, fn, tp)
        assert abs(m["precision"] - tp / (tp + fp)) < 1e-12 and abs(m["recall"] - tp / (tp + fn)) < 1e-12
        assert abs(m["roc_auc"] - roc_auc_score(y, s)) < 1e-12
        assert abs(m["pr_auc"] - average_precision_score(y, s)) < 1e-12


def test_rrcf_not_degenerate(pipeline):
    """Stage 1 flagged all 3000 rows with constant scores."""
    part = pd.read_csv(pipeline["out"] / "rrcf_results.csv")
    assert part["rrcf_score"].nunique() > 1000
    assert 0 < part["rrcf_prediction"].sum() < 1500
    assert roc_auc_score(part["actual_failure"], part["rrcf_score"]) > 0.6


def test_rrcf_leaf_keys_explain_stage1_bug():
    import rrcf
    t = rrcf.RCTree(random_state=0)
    pt = np.array([1.0, 2.0, 3.0])
    t.insert_point(pt, index=7)
    assert 7 in t.leaves and tuple(pt) not in t.leaves  # Stage 1 looked up the tuple -> never found


def test_eif_uses_extended_splits_and_pyod_is_not_eif():
    import inspect
    from src import anomaly_model_eif as eif
    assert eif.PARAMS["ndim"] > 1 and eif.PARAMS["coefs"] in ("normal", "uniform")   # Stage 4 selection (ndim=3, uniform)
    assert eif.BASELINE_PARAMS["ndim"] == 5 and eif.BASELINE_PARAMS["coefs"] == "normal"  # Stage 2/3 settings kept
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 5))
    import isotree
    s1 = isotree.IsolationForest(ndim=1, ntrees=100, random_seed=1, nthreads=1).fit(X).predict(X)
    s5 = isotree.IsolationForest(**{**eif.PARAMS, "ntrees": 100}, nthreads=1).fit(X).predict(X)
    assert not np.allclose(s1, s5)
