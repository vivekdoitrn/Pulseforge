"""Final-polish tests: integrity classification, hero video wiring, wording of the RRCF 0.2 mm result, packaging files. Saved files only; no locked data, no pipeline."""
import json, re
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest
from stage6 import integrity_phase2 as IP

ROOT = Path(__file__).resolve().parents[1]; DASH = ROOT / "stage6" / "dashboard"

@pytest.fixture
def mini(tmp_path, monkeypatch):
    root = tmp_path / "p"; (root / ".git").mkdir(parents=True); (root / "stage6/results/integrity").mkdir(parents=True)
    for rel, txt in {"a.txt": "one", "src/b.py": "x=1", ".git/index": "i0", ".git/config": "c0", ".git/logs/HEAD": "l0"}.items():
        f = root / rel; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(txt)
    from stage6 import integrity as I
    monkeypatch.setattr(I, "ROOT", root); monkeypatch.setattr(IP, "ROOT", root); monkeypatch.setattr(IP, "OUT", root / "stage6/results/integrity"); IP.create("t")
    return root

def test_clean_tree_verifies(mini): assert IP.verify("t")

def test_project_file_change_is_unauthorized(mini):
    (mini / "a.txt").write_text("two"); r = IP.classify("t")
    assert r["unauthorized_changed"] == ["a.txt"] and not IP.verify("t")

def test_missing_file_is_unauthorized(mini):
    (mini / "src/b.py").unlink(); assert IP.classify("t")["unauthorized_missing"] == ["src/b.py"]

def test_git_bookkeeping_is_expected_but_other_git_files_are_not(mini):
    (mini / ".git/index").write_text("i1"); (mini / ".git/logs/HEAD").write_text("l1")
    r = IP.classify("t"); assert sorted(r["expected_git_changes"]) == [".git/index", ".git/logs/HEAD"] and not r["unauthorized_changed"] and IP.verify("t")
    (mini / ".git/config").write_text("remote added"); r = IP.classify("t")
    assert r["unauthorized_changed"] == [".git/config"] and not IP.verify("t")      # a changed remote/config is never "expected"

def test_approved_change_only_counts_while_hash_matches(mini):
    (mini / "a.txt").write_text("two"); (mini / "stage6/results/integrity/approved_changes.json").write_text(json.dumps({"a.txt": {"sha256": IP.sha(mini / "a.txt"), "reason": "test"}}))
    assert IP.verify("t") and IP.classify("t")["approved_changes"] == ["a.txt"]
    (mini / "a.txt").write_text("three")                                           # edited again after approval
    assert not IP.verify("t")

def test_real_project_has_no_unauthorized_changes_against_every_manifest():
    for n in ("before_phase1", "before_phase2", "before_phase3", "before_phase4"):
        r = IP.classify(n); assert not r["unauthorized_changed"] and not r["unauthorized_missing"], (n, r["unauthorized_changed"][:5], r["unauthorized_missing"][:5])

def test_historical_manifests_still_contain_git_files():
    m = json.loads((ROOT / "stage6/results/integrity/manifest_before_phase3.json").read_text()); assert any(k.startswith(".git/") for k in m)

# ---- hero video
def test_hero_assets_are_small_and_present():
    for f, cap in (("hero_loop.mp4", 600_000), ("hero_loop.webm", 600_000), ("hero_poster.jpg", 150_000)):
        p = DASH / "static" / f; assert p.exists() and 10_000 < p.stat().st_size < cap, f
    assert "enableStaticServing = true" in (DASH / ".streamlit/config.toml").read_text()
    assert (DASH / "assets/ATTRIBUTION.md").exists()

def test_hero_markup_has_required_behaviour():
    src = (DASH / "core.py").read_text()
    for token in ("autoplay muted loop playsinline", 'poster="', "prefers-reduced-motion", 'id="pf-pause"', "Pause motion", "not connected to any machine or live data", "video/webm", "video/mp4"):
        assert token in src, token

def test_video_only_on_overview_page():
    users = [p.name for p in (DASH / "views").glob("*.py") if "hero(" in p.read_text()]; assert users == ["home.py"]

# ---- NASA wording
def _nasa_text(thr):
    at = AppTest.from_string("import sys; sys.path.insert(0, r'%s')\nfrom stage6.dashboard import core as C\nC.setup()\nfrom stage6.dashboard.views import nasa_results as V\nV.render()" % ROOT, default_timeout=120).run()
    at.radio[0].set_value(thr).run(); assert not at.exception
    return " ".join(m.value for m in at.markdown if "Reading this" in m.value)

def test_rrcf_at_0_2_mm_is_not_called_established():
    t = _nasa_text(0.2); assert "RRCF" in t and "not established" in t and "interval includes zero" in t

def test_no_such_caveat_when_all_detectors_are_established():
    t = _nasa_text(0.3); assert "not established" not in t and "IF, EIF, RRCF are above chance" in t

# ---- packaging / docs
def test_requirements_files_are_pinned():
    for f in ("requirements.txt", "requirements-dashboard.txt", "requirements-reports.txt", "requirements-ui-check.txt"):
        lines = [l.split("#")[0].strip() for l in (ROOT / f).read_text().splitlines() if l.split("#")[0].strip()]
        assert lines and all(re.match(r"^[A-Za-z0-9_.\-]+(==[0-9][^ ]*|<[0-9]+)$", l) for l in lines), (f, lines)
    assert "scipy" in (ROOT / "requirements.txt").read_text()

def test_readme_keeps_credit_license_and_citations():
    r = (ROOT / "README.md").read_text()
    for token in ("nimicWh", "MIT", "10.24432/C5HS5C", "Agogino", "not** a monitoring system", "Intentionally excluded"): assert token in r, token
    assert (ROOT / "LICENSE").read_text().startswith("MIT License")

def test_clean_copy_marker_only_excuses_declared_exclusions(mini):
    from stage6 import integrity as I
    (mini / ".git/index").unlink(); (mini / "a.txt").unlink()
    assert IP.classify("t")["unauthorized_missing"] == [".git/index", "a.txt"]      # no marker: everything missing is unauthorized
    (mini / "stage6/results/integrity/CLEAN_COPY.txt").write_text("clean copy")
    assert IP.classify("t")["unauthorized_missing"] == ["a.txt"]                    # marker: only the declared exclusions are excused
