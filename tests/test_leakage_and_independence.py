"""Leakage: flip every test label, re-run each model. Scores, thresholds, predictions must NOT change."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
MODS = {"if": "src.anomaly_model_if", "eif": "src.anomaly_model_eif",
        "rrcf": "src.anomaly_model_rrcf", "rf": "src.failure_model_rf"}


@pytest.mark.parametrize("key", list(MODS))
def test_changing_test_labels_changes_nothing_but_metrics(key, pipeline, split, tmp_path):
    import importlib
    flipped = copy.copy(split)
    flipped.y_test = 1 - split.y_test
    kwargs = {"with_shap": False} if key == "rf" else {}
    importlib.import_module(MODS[key]).run(split=flipped, output_dir=tmp_path, run_id="leak", **kwargs)
    a = pd.read_csv(tmp_path / f"{key}_results.csv")
    b = pd.read_csv(pipeline["out"] / f"{key}_results.csv")
    cols = [c for c in a.columns if c != "actual_failure"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    ta = json.loads((tmp_path / f"{key}_metrics.json").read_text())
    tb = json.loads((pipeline["out"] / f"{key}_metrics.json").read_text())
    # equal up to floating-point rounding: RF averages its trees in parallel, so the last binary digit can differ between runs
    assert ta["threshold"]["value"] == pytest.approx(tb["threshold"]["value"], rel=1e-12)
    assert ta["test_metrics"]["tp"] != tb["test_metrics"]["tp"] or ta["test_metrics"]["fn"] != tb["test_metrics"]["fn"]


# Each model run alone while the OTHER models' libraries are made un-importable.
BLOCK = {"if": ["isotree", "rrcf", "shap"], "eif": ["rrcf", "shap"], "rrcf": ["isotree", "shap"], "rf": ["isotree", "rrcf"]}


@pytest.mark.parametrize("key", list(MODS))
def test_each_model_runs_alone_and_reproduces_pipeline_output(key, pipeline, tmp_path):
    code = (
        "import sys, importlib\n"
        f"for n in {BLOCK[key]!r}: sys.modules[n] = None\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"r = importlib.import_module({MODS[key]!r}).run(output_dir={str(tmp_path)!r}, run_id='alone')\n"
        "print(r['status'])\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("ok")
    a = pd.read_csv(tmp_path / f"{key}_results.csv")
    b = pd.read_csv(pipeline["out"] / f"{key}_results.csv")
    pd.testing.assert_frame_equal(a, b)
