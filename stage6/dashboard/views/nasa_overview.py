"""NASA page 1: dataset, validation, the one approved exclusion, wear curves and how 'worn' was defined."""
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from stage6.dashboard import core as C, nasa_data as D

def render():
    C.page_header("Data and tool wear", "Real milling experiments from the NASA Ames Prognostics Data Repository (UC Berkeley BEST Lab). A separate research track, never combined with AI4I.", "nasa")
    d = C.need(D.REG, "validation", "cases", "scores")
    v, cases, sc = d["validation"], d["cases"], d["scores"]
    runs_file = int(v[v.check == "runs"].found.iloc[0]); valid = int(v[v.check == "structurally valid runs (kept)"].found.iloc[0]); vb = int(v[v.check == "kept runs with measured VB (usable for evaluation)"].found.iloc[0])
    c = st.columns(4); C.kpi(c[0], "Runs in the file", str(runs_file), "16 cases, 6 sensor channels"); C.kpi(c[1], "Structurally valid", str(valid), "one run excluded"); C.kpi(c[2], "With measured wear (VB)", str(vb), "the only runs ever labelled or scored"); C.kpi(c[3], "Cases (tools)", str(int(cases.case.nunique())), "evaluation holds out a whole case")
    st.write("")
    C.callout("warn", "Approved exclusion.", "Case 12, run 1 has 15,360 samples per channel instead of the documented 9,000 and no wear measurement. It was excluded explicitly; any other deviation would have stopped the experiment. "
              "Because it has no VB it could not have been a healthy training run or a labelled run, so it affects no fit, threshold or metric.")
    st.subheader("Wear grows with use")
    mats = st.multiselect("Material", [1, 2], default=[1, 2], format_func=D.MATERIAL.get)
    runs = sc[(sc.threshold_mm == 0.3) & (sc.model == "rf")][["case", "run_index", "material", "VB"]].sort_values(["case", "run_index"]).copy(); runs["order"] = runs.groupby("case").cumcount() + 1
    fig = go.Figure(); col = {1: "#7E9FD0", 2: "#E3A15A"}
    for cs, g in runs[runs.material.isin(mats)].groupby("case"):
        m = int(g.material.iloc[0]); fig.add_trace(go.Scatter(x=g.order, y=g.VB, mode="lines+markers", name=f"case {cs}", legendgroup=D.MATERIAL[m], line=dict(color=col[m], width=1.4), marker=dict(size=5), opacity=.85,
                                                              hovertemplate=f"case {cs} · {D.MATERIAL[m]}<br>measured run #%{{x}}<br>VB %{{y:.2f}} mm<extra></extra>"))
    for t, dash in zip(D.THRESHOLDS, ("dot", "solid", "dash")): fig.add_hline(y=t, line_dash=dash, line_color=C.TEXT, line_width=1, annotation_text=f"{t} mm", annotation_position="top left", annotation_font_color=C.MUTED)
    fig.update_layout(title="Flank wear VB of each case across its measured runs", xaxis_title="Measured run number within the case", yaxis_title="VB (mm)", showlegend=False)
    st.plotly_chart(C.style(fig, 400, False), width="stretch", config=C.PLOT_CFG); C.provenance(D.REG["scores"][0])
    st.caption("Blue = cast iron, orange = steel. Lines are the three worn thresholds used (0.2, 0.3 and 0.4 mm). Run number counts only runs whose wear was measured.")
    a, b = st.columns(2)
    with a:
        st.markdown("**How 'worn' was defined**")
        st.markdown("- The dataset has no worn/healthy label. It was defined here from the measured wear VB **before** seeing results.\n- **Worn** = VB ≥ **0.3 mm** (main). Sensitivity checks use 0.2 and 0.4 mm.\n- **Healthy for fitting the detectors** = VB < 0.15 mm, from training cases only.\n- Runs without a measured VB are never filled in or guessed.")
    with b:
        w = cases.melt(id_vars="case", value_vars=["worn_runs_0.2", "worn_runs_0.3", "worn_runs_0.4"], var_name="t", value_name="n"); tot = int(cases.runs_with_VB.sum())
        fig = go.Figure(go.Bar(x=["0.2 mm", "0.3 mm", "0.4 mm"], y=[int(cases[f"worn_runs_{t}"].sum()) for t in ("0.2", "0.3", "0.4")], marker_color=C.ACCENT["nasa"], hovertemplate="%{x}: %{y} worn runs<extra></extra>",
                               text=[f"{int(cases[f'worn_runs_{t}'].sum()) / tot:.0%}" for t in ("0.2", "0.3", "0.4")], textposition="outside"))
        fig.update_layout(title=f"Worn runs among the {tot} measured runs", yaxis_title="Runs", yaxis_range=[0, tot]); st.plotly_chart(C.style(fig, 260, False), width="stretch", config=C.PLOT_CFG)
    with st.expander("Case summary and validation checks"):
        cs = cases.assign(material=cases.material.map(D.MATERIAL)).rename(columns={"case": "Case", "material": "Material", "runs": "Runs", "runs_with_VB": "Runs with VB", "max_VB": "Max VB (mm)", "healthy_runs": "Healthy runs (VB<0.15)"})
        st.dataframe(cs, hide_index=True, width="stretch")
        vv = v[["check", "documented", "found", "ok"]].astype(str).replace({"nan": "", "True": "✔", "False": "✘"}); st.dataframe(vv.rename(columns={"check": "Check", "documented": "Documented", "found": "Found", "ok": "OK"}), hide_index=True, width="stretch")
    C.provenance(D.REG["validation"][0], D.REG["cases"][0])
