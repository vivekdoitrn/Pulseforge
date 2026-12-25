from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "pump_dashboard.py")


def test_dashboard_loads_regenerated_outputs(pipeline, monkeypatch):
    monkeypatch.setenv("PULSEFORGE_OUTPUT_DIR", str(pipeline["out"]))
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception and not at.error
    assert len(at.tabs) == 6
    for key in ("if", "eif", "rrcf"):           # the selector must drive the anomaly tab for every detector
        at.sidebar.selectbox[0].select(key).run()
        assert not at.exception
    warning = " ".join(w.value for w in at.warning).lower()
    assert "synthetic" in warning and "mean-time-between-failures" in warning  # limitation is stated
    page = " ".join(m.value for m in at.markdown).lower() + " ".join(str(t.label) for t in at.tabs).lower()
    assert "plc" not in page and "remaining useful life" not in page
    assert "RUL" not in " ".join(str(t.label) for t in at.tabs)


def test_dashboard_reports_missing_outputs_clearly(tmp_path, monkeypatch):
    monkeypatch.setenv("PULSEFORGE_OUTPUT_DIR", str(tmp_path))
    at = AppTest.from_file(APP).run()
    assert not at.exception and "python run_pipeline.py" in at.error[0].value
