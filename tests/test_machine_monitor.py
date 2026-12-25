from stage6.dashboard import simulation as S


def test_scenarios():
    for mode, expected in zip(S.SCENARIOS, [{"Normal","Watch","Warning"}, {"Normal"},
                                            {"Normal","Warning"}, {"Normal","Warning"}, {"Normal","Watch"}]):
        rows, events = [], []
        for _ in range(135):
            S.advance(rows, events, mode)
            row = rows[-1]
            assert all(0 <= row[k] <= 1 for k in ("risk", "anomaly"))
        assert {e["state"] for e in events} == expected
        assert rows[-1]["state"] == "Normal"
        assert len(rows) == 90 and len(events) <= 15


def test_controls():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string("from stage6.dashboard.views import monitor; monitor.render()", default_timeout=30).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception and not app.session_state["lab_running"]
    t = app.session_state["lab_rows"][-1]["tick"]
    app.selectbox[1].select("Power").run()
    assert app.session_state["lab_rows"][-1]["tick"] == t
    app.selectbox[0].select("Overload").run()
    assert app.session_state["lab_profile"] == "Overload"
    app.button[0].click().run()
    assert app.session_state["lab_running"]
    for _ in range(10):
        app.run()
    assert app.session_state["lab_rows"][-1]["state"] == "Warning"
    app.button[1].click().run()
    assert not app.exception and app.session_state["lab_rows"][-1]["tick"] == 6
