"""AI4I page 3: explainability. RF SHAP is additive (probability units). Detector 'sensitivity' is NOT additive: it only says how much the score moves when sensor values are neutralised."""
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from stage6.dashboard import core as C, ai4i_data as D

def render():
    C.page_header("Explainability", "Which sensor readings drive each model's output, and whether that matches how the dataset defines each failure.", "ai4i")
    d = C.need(D.REG, "xai_rf", "xai_rf_rule", "xai_det", "xai_det_rule", "xai_cases")
    C.tier_badge("dev")
    view = st.radio("View", ["Random Forest · SHAP", "Detectors · sensitivity", "Worked examples"], horizontal=True, label_visibility="collapsed")
    {"Random Forest · SHAP": _rf, "Detectors · sensitivity": _det, "Worked examples": _cases}[view](d)

def _rf(d):
    imp = d["xai_rf"].set_index("feature"); groups = {"All failures": "mean_abs_shap_failures", "All normal rows": "mean_abs_shap_normal"} | {D.TYPE_NAME[t]: f"mean_abs_shap_{t}" for t in D.FAILURE_TYPES if f"mean_abs_shap_{t}" in imp.columns}
    g = st.selectbox("Rows to explain", list(groups), index=0)
    s = imp[groups[g]].sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=C.MODEL_COLOR["rf"], hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(title=f"Mean |SHAP| — {g}", xaxis_title="Average effect on the forest's failure probability (probability units)", yaxis_title="")
    a, b = st.columns([3, 2]); a.plotly_chart(C.style(fig, 340, False), width="stretch", config=C.PLOT_CFG)
    rule = d["xai_rf_rule"].copy(); rule = rule[rule.top1_is_defining_input.notna()]
    fig = go.Figure(); fig.add_trace(go.Bar(name="Top feature is a defining input", x=rule.failure_type, y=rule.top1_is_defining_input, marker_color=C.MODEL_COLOR["rf"], hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    fig.add_trace(go.Scatter(name="Chance", x=rule.failure_type, y=rule.chance_level, mode="markers", marker=dict(symbol="line-ew", size=26, line=dict(width=3, color=C.MUTED)), hovertemplate="chance %{y:.0%}<extra></extra>"))
    fig.update_layout(title="Does SHAP point at the inputs that define the failure?", yaxis_tickformat=".0%", yaxis_range=[0, 1.05]); b.plotly_chart(C.style(fig, 340), width="stretch", config=C.PLOT_CFG)
    C.provenance(D.REG["xai_rf"][0], D.REG["xai_rf_rule"][0])
    C.callout("info", "Reading this.", "SHAP values are additive for the Random Forest: for each row the base value plus all feature effects equals the forest's predicted probability. "
              "For power, heat and overstrain failures the top feature is usually one of the inputs the dataset uses to define that failure (well above chance). "
              "This shows the model learned the dataset's rules, not physical causes. The data is synthetic.")

def _det(d):
    m = st.radio("Detector", ["if", "eif", "rrcf"], horizontal=True, format_func=lambda k: C.MODEL_FULL[k], key="xai_det_m")
    s = d["xai_det"]; s = s[s.model == m].set_index("group"); order = [g for g in ["normal", "failures", "TWF", "HDF", "PWF", "OSF", "RNF"] if g in s.index]
    cols = [f"mean_abs_sens_{x}" for x in D.SENSORS]
    z = s.loc[order, cols].to_numpy(float)
    fig = go.Figure(go.Heatmap(z=z, x=list(D.SENSORS), y=[f"{g} (n={int(s.loc[g, 'n'])})" for g in order], colorscale=[[0, C.PANEL], [1, C.MODEL_COLOR[m]]], zmin=0, text=np.round(z, 3), texttemplate="%{text}", hovertemplate="%{y}<br>%{x}: %{z:.3f}<extra></extra>", colorbar=dict(title="sensitivity")))
    fig.update_layout(title=f"{C.MODEL_FULL[m]}: score change when one sensor is neutralised (mean absolute)", yaxis_autorange="reversed")
    a, b = st.columns([3, 2]); a.plotly_chart(C.style(fig, 390, False), width="stretch", config=C.PLOT_CFG)
    r = d["xai_det_rule"]; r = r[r.model == m]; r = r[r.failure_type.isin(["HDF", "PWF", "OSF", "TWF"])]
    fig = go.Figure(); fig.add_trace(go.Bar(name="Top sensor group is a defining one", x=r.failure_type, y=r.top1_group_is_defining, marker_color=C.MODEL_COLOR[m], hovertemplate="%{x}: %{y:.0%}<extra></extra>"))
    fig.add_trace(go.Scatter(name="Chance", x=r.failure_type, y=r.chance_level, mode="markers", marker=dict(symbol="line-ew", size=26, line=dict(width=3, color=C.MUTED)), hovertemplate="chance %{y:.0%}<extra></extra>"))
    fig.update_layout(title="Agreement with the dataset's failure rules", yaxis_tickformat=".0%", yaxis_range=[0, 1.05]); b.plotly_chart(C.style(fig, 390), width="stretch", config=C.PLOT_CFG)
    C.provenance(D.REG["xai_det"][0], D.REG["xai_det_rule"][0])
    near = r[(r.top1_group_is_defining - r.chance_level) < 0.10]
    if len(near): st.caption("Near chance for this detector: " + ", ".join(f"{t} ({v:.0%} vs {c:.0%} by chance)" for t, v, c in zip(near.failure_type, near.top1_group_is_defining, near.chance_level)) + ". There the top sensor group does not reliably match the dataset's rule.")
    C.callout("warn", "Sensitivity is not an additive explanation.", "These numbers measure how far a row's anomaly score moves when a sensor's reading is replaced by a normal value. Temperatures are neutralised together because they move together. "
              "They do not add up to the anomaly score and must not be read as shares of it. Isolation-forest SHAP was dropped because it was not additive on the anomaly-score scale. RRCF scores also change slightly when scored twice (about 0.83 rank correlation).")

def _cases(d):
    c = d["xai_cases"].copy(); c["label"] = c.failure_type.astype(str) + " · " + c.case.astype(str)
    pick = st.selectbox("Example row", c.label.tolist()); r = c[c.label == pick].iloc[0]
    st.markdown(f"**Type {r.get('Type', '?')}**, actual failure: **{'yes' if r.actual_failure == 1 else 'no'}**. Rows are from development cross-validation (out-of-fold), not from the locked set.")
    z = [float(r[f"z_{x}"]) for x in D.SENSORS if f"z_{x}" in c.columns]
    a, b = st.columns(2)
    fig = go.Figure(go.Bar(x=z, y=list(D.SENSORS), orientation="h", marker_color=[C.BAD if abs(v) >= 2 else "#8d9bb0" for v in z], customdata=[float(r[x]) for x in D.SENSORS], hovertemplate="%{y}: value %{customdata}<br>%{x:+.2f} standard deviations from the typical row<extra></extra>"))
    fig.add_vline(x=0, line_color=C.MUTED); fig.update_layout(title="Sensor readings vs a typical row (z-score)", xaxis_title="Standard deviations from the mean", yaxis_autorange="reversed"); a.plotly_chart(C.style(fig, 330, False), width="stretch", config=C.PLOT_CFG)
    rows = [{"Model": "Random Forest", "Output": f"prob. {r.rf_probability:.3f} (cut {r.rf_threshold:.3f})", "Verdict": "flagged" if bool(r.rf_flag) else "not flagged", "What moved it": r.get("rf_top_shap_inputs", "")}]
    for k in ("if", "eif", "rrcf"):
        if f"{k}_score" in c.columns: rows.append({"Model": C.MODEL_FULL[k], "Output": f"anomaly score {r[f'{k}_score']:.3f}", "Verdict": "flagged" if bool(r[f"{k}_flag"]) else "not flagged", "What moved it": r.get(f"{k}_top_sensitivity_groups", "")})
    b.markdown("**What each model said about this row**")
    df = pd.DataFrame(rows)
    b.dataframe(df[["Model", "Verdict", "Output"]], hide_index=True, width="stretch")
    moved = [f"**{x['Model']}**: {x['What moved it']}" for x in rows if str(x["What moved it"]).strip() and str(x["What moved it"]) != "nan"]
    if moved: b.caption("Largest contributors. " + " · ".join(moved))
    C.provenance(D.REG["xai_cases"][0])
    st.caption("RF effects are SHAP values (additive, probability units). Detector entries are sensitivities (not additive). Eleven rows were chosen in Phase 2 to illustrate each failure type, including a miss.")
