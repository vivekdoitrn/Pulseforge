"""Shared fixtures. Everything runs the REAL pipeline with the REAL installed libraries."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    """Run the DEFAULT command (no arguments) once, into a temp folder."""
    out = tmp_path_factory.mktemp("outputs")
    proc = subprocess.run([sys.executable, "run_pipeline.py", "--output-dir", str(out)],
                          cwd=ROOT, capture_output=True, text=True)
    return {"out": out, "proc": proc,
            "summary": json.loads((out / "run_summary.json").read_text()),
            "consolidated": pd.read_csv(out / "consolidated_results.csv")}


@pytest.fixture(scope="session")
def split():
    from src.common import make_split
    return make_split()
