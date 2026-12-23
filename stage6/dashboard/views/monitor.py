"""Simulation lab, independent of research pages and their saved metrics."""
import streamlit as st
import plotly.graph_objects as go
from stage6.dashboard import core as C, simulation as S

COLORS = {"Normal": "#53DAB4", "Watch": "#F2BD57", "Warning": "#FF877C"}
SIGNALS = {"Speed": ("rpm", "rpm"), "Torque": ("torque", "N·m"),
           "Temperature gap": ("gap", "K"), "Power": ("power", "W")}


def chart(rows, keys, limits=()):
    fig = go.Figure()
    for label, key, color in keys:
        fig.add_scatter(x=[r["tick"] for r in rows], y=[r[key] for r in rows],
                        name=label, mode="lines", line=dict(color=color, width=2.5),
                        hovertemplate=label + "  %{y:.3f}<extra></extra>")
    for value, color in limits:
        fig.add_hline(y=value, line_dash="dot", line_color=color, opacity=.75)
    fig.update_layout(height=240, margin=dict(l=4, r=8, t=12, b=4), showlegend=False,
                      hovermode="x unified", dragmode=False, paper_bgcolor="#151B23",
                      plot_bgcolor="#151B23")
    end = rows[-1]["tick"]
    fig.update_xaxes(title_text="Simulation time (s)", range=[max(0, end-89), max(30, end)])
    if limits:
        fig.update_yaxes(range=[0, 1.04], dtick=.25)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False},
                    key="lab_" + keys[0][1])


def render():
    st.markdown('<div style="color:#53DAB4;letter-spacing:2px;font-size:.78rem;font-weight:700">SIMULATION LAB &nbsp; / &nbsp; MILL 01</div>', unsafe_allow_html=True)
    st.title("Machine monitor")
    st.caption("Simulated readings · No hardware connected · Demo scores only")
    state = st.session_state
    a, b, c, d = st.columns([3, 2, 1.3, 1.3], vertical_alignment="bottom")
    mode = a.selectbox("Scenario", S.SCENARIOS, key="lab_mode")
    signal = b.selectbox("Sensor trace", list(SIGNALS), key="lab_signal")
    state.setdefault("lab_running", True)
    if c.button("Pause" if state.lab_running else "Resume", width="stretch", type="primary"):
        state.lab_running = not state.lab_running
        st.rerun()
    if d.button("Restart", width="stretch") or state.get("lab_profile") != mode:
        state.lab_profile = mode
        state.lab_rows, state.lab_events = [], []
        for _ in range(6):
            S.advance(state.lab_rows, state.lab_events, mode)
    if mode == S.SCENARIOS[0]:
        st.caption("Guided cycle   /   Cooling stress → Overload → Speed surge   ·   Each 45-second cycle includes recovery.")

    @st.fragment(run_every=1.0 if state.lab_running else None)
    def panel():
        rows, events = state.lab_rows, state.lab_events
        if state.lab_running:
            S.advance(rows, events, mode)
        now = rows[-1]
        color = COLORS[now["state"]]
        clock = "RUNNING" if state.lab_running else "PAUSED"
        cut = S.models()["cut"]
        st.markdown(f"""<div style="background:#151B23;border-left:4px solid {color};padding:14px 18px;border-radius:6px;display:flex;gap:16px;align-items:center;flex-wrap:wrap">
        <strong style="color:{color}">● &nbsp; {now['state'].upper()}</strong>
        <span>{now['phase']}</span><span style="margin-left:auto;color:#BCC9D7;font:13px monospace">{clock} &nbsp; T+{now['tick']:03d}s</span></div>""", unsafe_allow_html=True)
        cards = st.columns(4)
        for col, (name, (key, unit)) in zip(cards, SIGNALS.items()):
            C.kpi(col, name, f"{now[key]:,.1f}" if key == "torque" else f"{now[key]:.2f}" if key == "gap" else f"{now[key]:,.0f}", unit)
        left, right = st.columns(2)
        with left:
            key, unit = SIGNALS[signal]
            st.markdown(f"**{signal}**  ·  {unit}")
            st.caption("Generated sensor readings · Last 90 samples")
            chart(rows, [(signal, key, "#53DAB4")])
        with right:
            st.markdown(f"**Model signals**  ·  {'Anomaly detected' if now['unusual'] else 'No anomaly flag'}")
            st.markdown(f"<div style='font-size:.87rem'><span style='color:#F2BD57'>● Failure score {now['risk']:.3f}</span> &nbsp; <span style='color:#69BAF9'>● Anomaly {now['anomaly']:.3f}</span></div>", unsafe_allow_html=True)
            chart(rows, [("RF", "risk", "#F2BD57"), ("IF", "anomaly", "#69BAF9")],
                  [(S.LIMIT, "#F2BD57"), (cut, "#69BAF9")])
        st.caption(f"Warning when the failure score reaches {S.LIMIT:.2f}. Watch when only the anomaly score crosses {cut:.3f}. Dotted lines show these demo limits.")
        st.markdown("**Event log**  ·  Latest changes first")
        for row in events[:5]:
            reason = []
            if row["risk"] >= S.LIMIT:
                reason.append("High failure score")
            if row["unusual"]:
                reason.append("Unusual sensor pattern")
            detail = " + ".join(reason) or ("Baseline" if not row["tick"] else "Back within limits")
            st.markdown(f'<div style="padding:8px 0;border-top:1px solid #263040;font-size:.9rem"><code>T+{row["tick"]:03d}s</code> &nbsp; <b style="color:{COLORS[row["state"]]}">{row["state"]}</b> &nbsp; {detail} · {row["phase"]}</div>', unsafe_allow_html=True)
    panel()
    with st.expander("How the simulation works"):
        st.write("One tick represents one simulated second. Speed and torque determine power. The temperature gap is process minus air temperature. Tool wear stays at 94 minutes.")
        st.write("Separate Random Forest and Isolation Forest models score each generated sample. They use AI4I development data only. The anomaly limit is the healthy training set’s 98th percentile. The scores describe current conditions and do not predict time to failure.")
        st.caption("Demo only. No validated performance on these scenarios. See SIMULATOR.md for the build and data source.")
