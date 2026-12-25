"""Stage 6 Phase 2 tests. DEV-only; none of these tests runs run_pipeline.py or reads the locked rows."""
import json
import numpy as np, pandas as pd, pytest
from pathlib import Path
from stage6 import engine6 as E, perturbations as P, robustness as R, xai_detectors as XD, integrity_phase2 as IP
RES = E.RESULTS / "phase2"

@pytest.fixture(scope="module")
def raw_ref():
    d = E.dev(); raw = d[P.SENSORS].reset_index(drop=True); y = E.y_dev(); return raw, P.reference(raw[y == 0])

def test_corruptions_never_modify_inputs(raw_ref):
    raw, ref = raw_ref; before = raw.copy()
    for sc in P.scenarios("if"): P.apply(raw, ref, sc)
    assert raw.equals(before)

def test_corruptions_are_reproducible_and_seed_dependent(raw_ref):
    raw, ref = raw_ref
    a, b, c = P.noise(raw, ref, 0.5, 1), P.noise(raw, ref, 0.5, 1), P.noise(raw, ref, 0.5, 2)
    assert a.equals(b) and not a.equals(c) and P.digest(a) == P.digest(b) != P.digest(c)

def test_noise_size_and_missing_rate(raw_ref):
    raw, ref = raw_ref; n = P.noise(raw, ref, 1.0, 3)
    for s in ["AirTemp", "ProcessTemp", "Torque"]: assert abs((n[s] - raw[s]).std() / ref["sd"][s] - 1.0) < 0.05
    out, mask = P.missing_random(raw, ref, 0.2, 4); assert abs(mask.mean() - 0.2) < 0.01
    for j, s in enumerate(P.SENSORS): assert np.allclose(out.loc[mask[:, j], s], ref["median"][s]); assert np.allclose(out.loc[~mask[:, j], s], raw.loc[~mask[:, j], s])

def test_sensor_missing_bias_gain_exact(raw_ref):
    raw, ref = raw_ref
    assert (P.sensor_missing(raw, ref, "Torque")["Torque"] == ref["median"]["Torque"]).all()
    assert np.allclose(P.bias(raw, ref, "AirTemp", 1.0)["AirTemp"] - raw["AirTemp"], ref["sd"]["AirTemp"])
    assert np.allclose(P.gain(raw, "RotSpeed", 1.1)["RotSpeed"], raw["RotSpeed"] * 1.1); assert (P.noise(raw, ref, 5.0, 1)[P.NONNEG] >= 0).all().all()

def test_other_sensors_untouched(raw_ref):
    raw, ref = raw_ref; b = P.bias(raw, ref, "Torque", 1.0)
    assert b.drop(columns="Torque").equals(raw.drop(columns="Torque"))

def test_derived_features_follow_corrupted_sensors(raw_ref):
    from src import features as F
    raw, ref = raw_ref; c = P.bias(raw, ref, "Torque", 1.0); X0 = F.build(raw, "F8_derived_only"); X1 = F.build(c, "F8_derived_only")
    assert not np.allclose(X0["Power"], X1["Power"]) and not np.allclose(X0["Strain"], X1["Strain"]); assert np.allclose(X0["TempDiff"], X1["TempDiff"])

def test_scenario_registry():
    full, red = P.scenarios("if"), P.scenarios("rrcf"); assert len(full) == 55 and len(red) == 21
    assert {s["name"] for s in red} <= {s["name"] for s in full}; assert P.scenarios("eif") == full == P.scenarios("rf")

def test_shift_weights(raw_ref):
    raw, ref = raw_ref; w = P.tilt_weights(raw, ref, "ToolWear", 1.0); assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all()
    assert np.average(raw["ToolWear"], weights=w) > raw["ToolWear"].mean()
    tw = P.type_weights(np.array(["L", "H", "M"]), 5.0); assert np.isclose(tw[1], 5 * tw[0])

def test_original_dataset_unchanged():
    import hashlib
    from stage4 import engine as e4
    assert hashlib.sha256(Path(e4.DATASET_PATH).read_bytes()).hexdigest() == "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"

@pytest.mark.parametrize("model", ["if", "eif", "rf", "rrcf"])
def test_clean_block_reproduces_phase1_scores(model):
    fs = [R.path(model, k) for k in R.FOLDS[model] if R.path(model, k).exists()]
    if not fs: pytest.skip("robustness cache not built for " + model)
    for f in fs: assert float(np.load(f)["max_clean_err"]) < 1e-9

def test_rf_shap_additive_on_probability_scale():
    f = RES / "xai_rf_shap_oof.csv"
    if not f.exists(): pytest.skip("not built")
    d = pd.read_csv(f); s = d[[c for c in d.columns if c.startswith("shap_") and c != "shap_base"]].sum(axis=1)
    assert np.abs(s + d["base_value"] - d["proba"]).max() < 1e-9; assert len(d) == 7000 and d.row_index.is_unique

def test_if_treeshap_verdict_is_recorded_and_not_score_additive():
    f = RES / "xai_if_treeshap_verification.json"
    if not f.exists(): pytest.skip("not built")
    j = json.loads(f.read_text()); assert j["treeshap_base_plus_sum_vs_mean_path_length_max_err"] < 1e-8; assert j["treeshap_base_plus_sum_vs_anomaly_score_max_err"] > 1.0

def test_occlusion_cache_shapes_and_clean_scores():
    for m in ("if", "eif"):
        L = XD._load(m)
        if not L: pytest.skip("occlusion cache not built")
        for k, z in L: assert z["sens"].shape == (len(z["rows"]), 5) and np.isfinite(z["sens"]).all() and float(z["max_diff"]) < 1e-6; assert int(z["y"].sum()) > 0

def test_occlusion_formula_on_toy_scorer():
    # score depends only on column 0: sensitivity of column 1 must be 0, of column 0 = x0 - mean(ref0)
    score = lambda A: A[:, 0] * 2.0; x = np.array([[3.0, 9.0]]); refs = np.array([[1.0, 5.0], [2.0, 6.0]])
    sens = [score(x)[0] - np.mean([score(np.where(np.arange(2) == j, r, x[0])[None])[0] for r in refs]) for j in range(2)]
    assert sens[1] == 0 and np.isclose(sens[0], 2 * (3.0 - 1.5))

def test_phase1_and_original_files_preserved():
    if not (E.RESULTS / "integrity" / "manifest_before_phase2.json").exists(): pytest.skip("no manifest")
    assert IP.verify("before_phase2")

