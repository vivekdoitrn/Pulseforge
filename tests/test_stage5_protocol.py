"""Stage 5 tests: locked-set discipline, leakage, model independence, reproducibility, frozen configuration."""
import ast, importlib, re
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent

def _executable_names(path):
    """Names and attributes used in executable code (docstrings/comments ignored)."""
    names = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Name): names.add(n.id)
        elif isinstance(n, ast.Attribute): names.add(n.attr)
        elif isinstance(n, ast.alias): names.add(n.name)
    return names

def test_only_final5_scores_reads_locked_rows_in_stage5():
    offenders = [p.name for p in (ROOT / "stage5").glob("*.py") if p.name != "final5_scores.py"
                 and _executable_names(p) & {"load_locked", "X_test", "y_test", "test_index"}]
    assert offenders == [], f"These Stage 5 scripts touch the locked rows: {offenders}"
    assert "load_locked" in _executable_names(ROOT / "stage5" / "final5_scores.py")      # and it really is the reader

def test_stage4_scripts_still_do_not_read_locked_rows():
    offenders = [p.name for p in (ROOT / "stage4").glob("*.py") if p.name not in ("engine.py", "final_scores.py") and re.search(r"\bload_locked\s*\(", p.read_text())]
    assert offenders == []

def test_all_stage5_experiments_use_the_stage4_dev_rows_and_folds():
    from stage4 import engine
    from stage5 import engine5
    f5, f4 = engine5.folds(), list(engine.folds(engine.load_dev()))
    assert len(f5) == 15 and all((a[2] == b[2]).all() and (a[3] == b[3]).all() for a, b in zip(f5, f4))
    assert len(engine5.dev()) == 7000

def test_frozen_final_config_matches_the_adopted_src_settings():
    from stage5.final_config import FINAL5
    mods = {"if": "src.anomaly_model_if", "eif": "src.anomaly_model_eif", "rrcf": "src.anomaly_model_rrcf", "rf": "src.failure_model_rf",
            "lof": "src.anomaly_model_lof", "ocsvm": "src.anomaly_model_ocsvm"}
    for k, mod in mods.items():
        m = importlib.import_module(mod)
        assert m.FEATURE_SET == FINAL5[k]["fs"], k
        if FINAL5[k]["params"] is not None:
            want = {**FINAL5[k]["params"]}; got = {kk: vv for kk, vv in m.PARAMS.items() if kk != "score"}
            assert got == want, k

def test_with_feature_set_keeps_rows_labels_and_split():
    from src.common import make_split, with_feature_set
    s = make_split(); s2 = with_feature_set(s, "F8_derived_only")
    assert (s.X_train.index == s2.X_train.index).all() and (s.X_test.index == s2.X_test.index).all()
    assert (s.y_train.to_numpy() == s2.y_train.to_numpy()).all() and (s.y_test.to_numpy() == s2.y_test.to_numpy()).all()
    assert list(s2.X_train.columns) == ["RotSpeed", "ToolWear", "TempDiff", "Power", "Strain"]

def test_train_features_do_not_depend_on_test_rows():
    """Row-wise formulas: changing every test row must leave the training features identical (no fitted state)."""
    from src.common import make_split, with_feature_set
    s = make_split(); base = with_feature_set(s, "F7_core3_noabs").X_train.copy()
    s.df.loc[s.X_test.index, ["AirTemp", "ProcessTemp", "RotSpeed", "Torque", "ToolWear"]] *= 1.7
    assert with_feature_set(s, "F7_core3_noabs").X_train.equals(base)

def test_features_do_not_depend_on_labels():
    from src.common import make_split, with_feature_set
    s = make_split(); a = with_feature_set(s, "F8_derived_only").X_train.copy()
    s.df["actual_failure"] = 1 - s.df["actual_failure"]
    assert with_feature_set(s, "F8_derived_only").X_train.equals(a)

@pytest.mark.parametrize("name,kw", [("anomaly_model_lof", {"n_neighbors": 10, "scaler": "quantile", "metric": "euclidean"}),
                                     ("anomaly_model_ocsvm", {"nu": 0.05, "gamma": 0.1, "kernel": "rbf", "scaler": "standard"}),
                                     ("anomaly_model_if", None), ("anomaly_model_eif", None)])
def test_detectors_are_reproducible_and_see_only_normal_rows(name, kw):
    m = importlib.import_module(f"src.{name}")
    rng = np.random.default_rng(1); normal = rng.normal(size=(400, 5)); q = rng.normal(size=(30, 5))
    a = m.score_fn(normal, q, kw) if kw else m.score_fn(normal, q, {**m.PARAMS, **({"sample_size": 256} if "sample_size" in m.PARAMS else {"max_samples": 256}), **({"ntrees": 20} if "ntrees" in m.PARAMS else {"n_estimators": 20})})
    b = m.score_fn(normal, q, kw) if kw else m.score_fn(normal, q, {**m.PARAMS, **({"sample_size": 256} if "sample_size" in m.PARAMS else {"max_samples": 256}), **({"ntrees": 20} if "ntrees" in m.PARAMS else {"n_estimators": 20})})
    assert np.allclose(a, b) and a.shape == (30,)
    import inspect
    assert list(inspect.signature(m.score_fn).parameters)[:2] == ["normal", "query"]    # no label argument exists

def test_every_model_module_imports_no_other_model_and_new_detectors_too():
    for name in ("anomaly_model_if", "anomaly_model_eif", "anomaly_model_rrcf", "failure_model_rf", "anomaly_model_lof", "anomaly_model_ocsvm"):
        tree = ast.parse((ROOT / "src" / f"{name}.py").read_text()); imported = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module: imported.add(n.module); imported.update(f"{n.module}.{a.name}" for a in n.names)
        others = {f"src.{o}" for o in ("anomaly_model_if", "anomaly_model_eif", "anomaly_model_rrcf", "failure_model_rf", "anomaly_model_lof", "anomaly_model_ocsvm") if o != name}
        assert not (imported & others), f"{name} imports {imported & others}"

def test_run_pipeline_still_has_exactly_four_independent_models_and_no_ensemble():
    import run_pipeline
    assert run_pipeline.ORDER == ["if", "eif", "rrcf", "rf"]
    assert set(run_pipeline.MODEL_COLUMNS) == {"if", "eif", "rrcf", "rf"}

def test_new_scalers_are_fitted_on_normal_rows_only():
    from src.common import scale_on_normal
    rng = np.random.default_rng(0); normal = rng.normal(size=(300, 3)); q1 = rng.normal(size=(10, 3)); q2 = q1 * 50 + 9
    for kind in ("standard", "robust", "quantile", "yeojohnson"):
        a, _ = scale_on_normal(normal, q1, kind); b, _ = scale_on_normal(normal, q2, kind)
        assert np.allclose(a, b), kind            # the transformed normal rows never depend on the query rows
