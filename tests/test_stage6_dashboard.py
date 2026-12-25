"""Stage 6 Phase 4 dashboard tests. Read saved result files only; never touch the locked set, datasets or pipeline."""
import ast, hashlib, os, shutil, re
from pathlib import Path
import pandas as pd, pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / "stage6" / "dashboard"
VIEWS = ["home", "ai4i_models", "ai4i_failures", "ai4i_explain", "ai4i_robust", "nasa_overview", "nasa_results", "about"]

def run_view(v, root=None):
    env = f"import os; os.environ['PULSEFORGE_PROJECT_ROOT'] = r'{root}'\n" if root else ""
    code = env + f"import sys; sys.path.insert(0, r'{ROOT}')\nfrom stage6.dashboard import core as C\nC.setup()\nfrom stage6.dashboard.views import {v} as V\nV.render()"
    saved = os.environ.get("PULSEFORGE_PROJECT_ROOT")
    try: return AppTest.from_string(code, default_timeout=120).run()
    finally:                                   # the script sets the variable inside this process: restore it so other tests are not affected
        if saved is None: os.environ.pop("PULSEFORGE_PROJECT_ROOT", None)
        else: os.environ["PULSEFORGE_PROJECT_ROOT"] = saved

@pytest.mark.parametrize("v", VIEWS)
def test_view_renders_without_exception(v):
    at = run_view(v)
    assert not at.exception and not at.error

def test_app_registers_all_pages_in_two_separate_groups():
    src = (DASH / "app.py").read_text()
    for slug in ("ai4i-models", "ai4i-failures", "ai4i-explainability", "ai4i-robustness", "nasa-data", "nasa-results", "about"): assert slug in src

def _scan(pattern_files):
    for p in pattern_files: yield p, p.read_text()

def _code_strings(path):
    """String literals in code, excluding docstrings and human-readable regenerate hints (which may name a source in words)."""
    tree = ast.parse(path.read_text()); doc = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant): doc.add(id(n.body[0].value))
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc and not n.value.startswith("python -m") and "needs stage6" not in n.value]

def test_no_locked_or_raw_sources_referenced():
    bad = ["outputs/", "consolidated_results", "dataset_ai4", "mill.mat", "mill.zip", "run_pipeline", "ai4i2020.csv", "data/nasa_milling"]
    for p in DASH.rglob("*.py"):
        for lit in _code_strings(p):
            for b in bad: assert b not in lit, f"{p.name} uses {b} in code: {lit[:80]}"
    from stage6.dashboard import ai4i_data, nasa_data
    for reg in (ai4i_data.REG, nasa_data.REG):
        for v in reg.values(): assert v[0].startswith(("stage6/results/", "stage6/cache/phase3/nasa/", "stage5/results/final5_"))

def test_ai4i_and_nasa_modules_do_not_import_each_other():
    for p in DASH.rglob("*.py"):
        mods = set()
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.ImportFrom): mods.add((n.module or "") + "." + ",".join(a.name for a in n.names))
            if isinstance(n, ast.Import): mods |= {a.name for a in n.names}
        txt = " ".join(mods)
        if p.name.startswith("ai4i"): assert "nasa" not in txt, p.name
        if p.name.startswith("nasa"): assert "ai4i" not in txt, p.name

def test_forbidden_claims_absent_or_negated():
    for p, s in _scan(DASH.rglob("*.py")):
        low = s.lower()
        for w in ("plc", "factory deploy", "production-ready", "validated in industry"): assert w not in low, (p.name, w)
        for m in re.finditer(r"real-time|remaining useful life|forecast", low):
            ctx = low[max(0, m.start() - 120): m.end() + 40]
            assert any(k in ctx for k in ("not", "no ", "never", "nothing", "without", "isn't", "cannot")), (p.name, ctx)

def test_registered_files_exist_and_have_required_columns():
    from stage6.dashboard import ai4i_data, nasa_data
    for reg in (ai4i_data.REG, nasa_data.REG):
        for key, val in reg.items():
            rel, cols = val[0], (val[1] if len(val) > 1 else ())
            f = ROOT / rel
            assert f.exists(), f"{key}: {rel} missing"
            df = pd.read_csv(f, nrows=5)
            for c in cols: assert c in df.columns, (key, c)

def test_displayed_numbers_match_saved_csvs():
    s5 = pd.read_csv(ROOT / "stage5/results/final5_main.csv")
    at = run_view("ai4i_models"); at.radio[0].set_value(at.radio[0].options[-1]).run()
    assert not at.exception
    shown = " ".join(m.value for m in at.markdown)
    rf = s5[(s5.config == "s5") & (s5.model == "rf")].iloc[0]
    assert f"{rf.pr_auc:.3f}" in shown and f"{rf.f1:.3f}" in shown, "RF locked aggregate not displayed"
    nm = pd.read_csv(ROOT / "stage6/results/phase3/nasa/nasa_main_results.csv")
    rf3 = nm[(nm.model == "rf") & (nm.threshold_mm == 0.3)].pr_auc.iloc[0]
    at = run_view("nasa_results"); at.radio[0].set_value(0.3).run()
    assert f"{rf3:.3f}" in " ".join(m.value for m in at.markdown)

@pytest.mark.parametrize("mode", ["missing", "empty", "malformed"])
def test_missing_or_broken_results_give_friendly_error(tmp_path, mode):
    root = tmp_path / "proj"; (root / "stage6" / "results").mkdir(parents=True)
    if mode != "missing":
        for rel in ("stage6/results/phase1/ensemble_summary.csv", "stage6/results/phase3/nasa/nasa_main_results.csv"):
            f = root / rel; f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("" if mode == "empty" else "a,b\n1,2\n")
    for v in ("ai4i_models", "nasa_results", "ai4i_failures"):
        at = run_view(v, root)
        assert not at.exception, (mode, v, [e.value[:200] for e in at.exception])
        assert at.error or any("regenerate" in m.value.lower() or "missing" in m.value.lower() for m in at.markdown), (mode, v)

def test_original_dashboard_untouched():
    old = ROOT / "dashboard" / "pump_dashboard.py"
    assert old.exists()
    assert "st.set_page_config" in old.read_text() and not (ROOT / "dashboard" / ".streamlit").exists()
