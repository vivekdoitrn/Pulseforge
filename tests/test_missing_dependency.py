import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _run_blocking(pkg, out):
    code = (f"import sys, runpy; sys.modules[{pkg!r}] = None; sys.argv = ['run_pipeline.py', '--output-dir', {str(out)!r}]\n"
            "runpy.run_path('run_pipeline.py', run_name='__main__')")
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)


def test_missing_rrcf_is_reported_not_hidden(tmp_path):
    proc = _run_blocking("rrcf", tmp_path)
    assert proc.returncode == 1
    assert "pip install rrcf" in proc.stdout
    s = json.loads((tmp_path / "run_summary.json").read_text())
    assert s["models"]["rrcf"]["status"] == "failed" and s["all_four_models_ran"] is False
    assert all(s["models"][k]["status"] == "ok" for k in ("if", "eif", "rf"))
    c = pd.read_csv(tmp_path / "consolidated_results.csv")
    assert c["rrcf_score"].isna().all() and c["rrcf_prediction"].isna().all()  # empty, not 0
    assert not (tmp_path / "rrcf_results.csv").exists()


def test_missing_shap_marks_rf_partial_and_exit_1(tmp_path):
    proc = _run_blocking("shap", tmp_path)
    assert proc.returncode == 1
    s = json.loads((tmp_path / "run_summary.json").read_text())
    assert s["models"]["rf"]["status"] in ("failed", "partial")
    assert "shap" in s["models"]["rf"]["error"].lower()
