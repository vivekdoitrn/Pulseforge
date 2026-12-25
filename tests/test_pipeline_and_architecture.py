import ast
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILES = {"if": "anomaly_model_if", "eif": "anomaly_model_eif",
               "rrcf": "anomaly_model_rrcf", "rf": "failure_model_rf"}


def test_default_command_runs_all_four_models(pipeline):
    assert pipeline["proc"].returncode == 0, pipeline["proc"].stderr
    s = pipeline["summary"]
    assert s["models_requested"] == ["if", "eif", "rrcf", "rf"]
    assert s["all_four_models_ran"] is True
    assert {k: v["status"] for k, v in s["models"].items()} == {k: "ok" for k in MODEL_FILES}


def test_model_modules_do_not_import_each_other():
    """Static check: a model module may import src.common but never another model module."""
    for key, name in MODEL_FILES.items():
        tree = ast.parse((ROOT / "src" / f"{name}.py").read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                imported.update(f"{node.module}.{a.name}" for a in node.names)
            elif isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
        others = {f"src.{n}" for k, n in MODEL_FILES.items() if k != key}
        assert not (imported & others), f"{name} imports another model: {imported & others}"


def test_rf_inputs_are_only_functions_of_the_five_sensors(pipeline, split):
    """Stage 5: RF inputs are the Stage 5 feature set - the five sensors or row-wise formulas of them, never labels/flags/Type."""
    from src.common import FEATURES
    from src.features import FEATURE_SETS, ORIGINAL, ENGINEERED
    from src import failure_model_rf
    assert FEATURES == ["AirTemp", "ProcessTemp", "RotSpeed", "Torque", "ToolWear"]      # raw dataset sensors unchanged
    assert list(split.X_train.columns) == FEATURES                                        # the shared split still holds raw sensors
    info = json.loads((pipeline["out"] / "rf_metrics.json").read_text())
    assert info["features"] == FEATURE_SETS[failure_model_rf.FEATURE_SET]
    assert set(info["features"]) <= set(ORIGINAL) | set(ENGINEERED)


def test_rf_unaffected_by_anomaly_outputs(pipeline, split, tmp_path):
    """Run RF alone in an empty folder (no anomaly files exist): same predictions as in the full run."""
    from src import failure_model_rf
    failure_model_rf.run(split=split, output_dir=tmp_path, run_id="t", with_shap=False)
    alone = pd.read_csv(tmp_path / "rf_results.csv")
    full = pd.read_csv(pipeline["out"] / "rf_results.csv")
    pd.testing.assert_frame_equal(alone, full)
    assert not list(tmp_path.glob("if_*")) and not list(tmp_path.glob("rrcf_*"))
