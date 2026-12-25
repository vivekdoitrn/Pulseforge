"""Stage 6 Phase 3, AI4I TWF workstream tests. DEV-only; nothing here runs run_pipeline.py or reads the locked rows."""
import ast
import numpy as np, pandas as pd, pytest
from pathlib import Path
from stage6 import engine6 as E, integrity_phase2 as IP
from stage6.phase3.twf_ai4i import audit, wear_ceiling, model_behaviour as MB
ROOT = Path(E.ROOT); P3 = ROOT / "stage6" / "phase3"; OUT = E.RESULTS / "phase3" / "twf_ai4i"
FORBIDDEN = {"load_locked", "X_test", "y_test", "test_index", "locked_score", "locked_row_index", "final5_scores", "final_scores"}

def _names(path):
    t = ast.parse(path.read_text()); return {n.id for n in ast.walk(t) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)} | {a.name for n in ast.walk(t) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}

def test_phase3_code_never_references_locked_rows():
    for p in P3.rglob("*.py"): assert not (_names(p) & FORBIDDEN), p

def test_twf_and_nasa_packages_are_independent():
    def imports(path):
        out = set()
        for n in ast.walk(ast.parse(path.read_text())):
            if isinstance(n, ast.ImportFrom) and n.module: out.add(n.module)
            if isinstance(n, ast.Import): out |= {a.name for a in n.names}
        return out
    for p in (P3 / "twf_ai4i").glob("*.py"): assert not any("phase3.nasa" in m for m in imports(p)), p
    for p in (P3 / "nasa").glob("*.py"): assert not any("twf_ai4i" in m for m in imports(p)), p

def test_dev_table_facts():
    d = audit.load(); assert len(d) == 7000 and int(d.TWF.sum()) == 33 and d[d.TWF == 1].ToolWear.min() >= 200 and (d[d.TWF == 1].y == 1).all()

def test_hazard_table_accounts_for_every_row():
    h = pd.read_csv(OUT / "twf_hazard_by_wear.csv"); assert h.rows.sum() == 7000 and h.twf.sum() == 33 and (h.rate_ci_lo <= h.twf_rate).all() and (h.twf_rate <= h.rate_ci_hi).all()

def test_recall_at_budget_toy_and_tie_break():
    y = np.array([1, 0, 0, 1, 0]); s = np.array([.9, .8, .1, .7, .0]); w = np.zeros(5); assert wear_ceiling.recall_at_budget(y, s, w, 0.4) == 0.5
    s2 = np.array([1., 1., 1., 1., 1.]); w2 = np.array([10, 1, 1, 9, 1.]); assert wear_ceiling.recall_at_budget(y, s2, w2, 0.4) == 1.0      # ties broken by ToolWear

def test_pooled_scores_cover_every_dev_row_once():
    y = E.y_dev(); s, f = MB.pooled("if", y); assert len(s) == 7000 and (s != 0).all() and f.dtype == bool

def test_rule_row_matches_data():
    d = audit.load(); r = pd.read_csv(OUT / "twf_wear_benchmark.csv").set_index("benchmark").loc["rule_wear_ge_200 (as a yes/no alarm)"]; m = d.ToolWear >= 200
    assert int(r.alerts) == int(m.sum()) and np.isclose(r.precision, d.TWF[m].mean()) and np.isclose(r.recall, d.TWF[m].sum() / d.TWF.sum())

def test_phase1_phase2_and_original_files_preserved():
    if not (E.RESULTS / "integrity" / "manifest_before_phase3.json").exists(): pytest.skip("no manifest")
    assert IP.verify("before_phase3")
