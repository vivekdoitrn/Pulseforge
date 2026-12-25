"""Stage 6 protocol tests: no locked-set access, frozen Stage 5 configurations, protected files unchanged, new code isolated from the old system."""
import ast, json
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = {"load_locked", "X_test", "y_test", "test_index", "locked_score", "locked_row_index", "final5_scores", "final_scores"}

def _names(path):
    out = set()
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Name): out.add(n.id)
        elif isinstance(n, ast.Attribute): out.add(n.attr)
        elif isinstance(n, ast.alias): out.add(n.name.split(".")[-1])
    return out

def test_no_stage6_module_can_read_the_locked_rows():
    bad = {p.name: sorted(_names(p) & FORBIDDEN) for p in (ROOT / "stage6").glob("*.py") if _names(p) & FORBIDDEN}
    assert bad == {}, f"Stage 6 code references locked-set access: {bad}"

def test_stage6_data_is_exactly_the_7000_dev_rows():
    from src.common import make_split
    from stage6 import engine6 as E
    dev_idx = set(E.dev()["row_index"].tolist()); locked_idx = set(make_split().X_test.index.tolist())
    assert len(dev_idx) == 7000 and not (dev_idx & locked_idx)
    assert len(E.machine_type()) == 7000 and set(E.machine_type()) == {"L", "M", "H"}

def test_outer_folds_partition_dev_once_and_match_stage4_folds():
    from stage4 import engine
    from stage6 import engine6 as E
    f6 = E.outer_folds(5); f4 = list(engine.folds(engine.load_dev()))[:5]
    assert all((a[2] == b[2]).all() and (a[3] == b[3]).all() for a, b in zip(f6, f4))

def test_stage6_uses_the_frozen_stage5_configuration_unchanged():
    from stage5.final_config import FINAL5
    from stage6 import engine6 as E
    for m in E.MODELS:
        fs, params = E.config(m); assert fs == FINAL5[m]["fs"]
        if FINAL5[m]["params"] is not None: assert params == {k: v for k, v in FINAL5[m]["params"].items() if k != "score"}

def test_old_system_does_not_import_stage6():
    for p in list((ROOT / "src").glob("*.py")) + [ROOT / "run_pipeline.py", ROOT / "dashboard" / "pump_dashboard.py"]:
        assert not any(n.startswith("stage6") for n in _names(p)), p.name

def test_protected_files_unchanged_since_start_of_phase1():
    """Every file that existed when Stage 6 started (AI4I data, src, models, configs, Stage 3-5 results, old tests, dashboard, outputs) has the same hash."""
    from stage6 import integrity
    m = ROOT / "stage6" / "results" / "integrity" / "manifest_before_phase1.json"
    if not m.exists(): pytest.skip("manifest not present")
    assert integrity.verify("before_phase1"), json.loads((m.parent / "verify_before_phase1.json").read_text())

def test_ai4i_dataset_hash_unchanged():
    import hashlib
    h = hashlib.sha256((ROOT / "dataset" / "dataset_ai4.csv").read_bytes()).hexdigest()
    assert h == "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
