"""AI4I page 1: model comparison (development cross-validation primary; historical locked-set aggregates secondary)."""
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from stage6.dashboard import core as C, ai4i_data as D

def render():
    C.page_header("Model comparison", "Four independent models on the synthetic AI4I 2020 machine data: three anomaly detectors and one supervised classifier.", "ai4i")
    d = C.need(D.REG, "rules", "pr_curves", "ens_summary", "twf_counts")
    cnt = d["twf_counts"].set_index("quantity").value; base = float(cnt["all failures (label 1)"] / cnt["DEV rows"])
    tier = st.radio("Evidence tier", ["Development cross-validation (primary)", "Historical locked-set aggregates (Stage 5)"], horizontal=True, label_visibility="collapsed")
    if tier.startswith("Dev"): _dev(d, base)
    else: _locked()

def _dev(d, base):
    C.tier_badge("dev")
    rules = d["rules"]; r = rules[rules.rule == "max_f1"].set_index("model"); es = d["ens_summary"]; es = es[es.group == "single"].assign(k=lambda x: x.method.str.lower()).set_index("k")
    cols = st.columns(4)
    for c, m in zip(cols, D.MODELS):
        C.kpi(c, f'<span style="color:{C.MODEL_COLOR[m]}">●</span> {C.MODEL_FULL[m]}', C.fmt(es.loc[m, "pr_auc_pooled"]), f"PR-AUC · ROC {C.fmt(es.loc[m, 'roc_auc_pooled'])} · SD {C.fmt(es.loc[m, 'pr_auc_fold_sd'])}")
    st.write("")
    pick = st.multiselect("Models shown", list(D.MODELS), default=list(D.MODELS), format_func=C.MODEL_LABEL.get)
    pick = pick or list(D.MODELS)
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for m in pick:
            g = d["pr_curves"][d["pr_curves"].model == m].sort_values("recall")
            fig.add_trace(go.Scatter(x=g.recall, y=g.precision, mode="lines", name=C.MODEL_LABEL[m], line=dict(color=C.MODEL_COLOR[m], width=2.4, dash={"if": "solid", "eif": "dash", "rrcf": "dot", "rf": "solid"}[m]),
                                     hovertemplate=f"{C.MODEL_LABEL[m]}<br>recall %{{x:.2f}}<br>precision %{{y:.2f}}<extra></extra>"))
        fig.add_hline(y=base, line_dash="dot", line_color=C.MUTED, annotation_text=f"chance = failure rate {base:.3f}", annotation_font_color=C.MUTED, annotation_position="bottom right")
        fig.update_layout(title="Precision-recall curves (out-of-fold, pooled)", xaxis_title="Recall", yaxis_title="Precision", xaxis_range=[0, 1], yaxis_range=[0, 1.02])
        st.plotly_chart(C.style(fig, 380), width="stretch", config=C.PLOT_CFG)
    with b:
        fig = go.Figure()
        for met, col in (("precision", "#cfd6e2"), ("recall", "#8d9bb0"), ("f1", "#E0A526")):
            ci = [C.parse_ci(r.loc[m, met + "_ci"]) for m in pick]
            fig.add_trace(go.Bar(name=met.upper() if met == "f1" else met.capitalize(), x=[C.MODEL_LABEL[m] for m in pick], y=[r.loc[m, met] for m in pick], marker_color=col,
                                 error_y=dict(type="data", symmetric=False, array=[hi - r.loc[m, met] for m, (lo, hi) in zip(pick, ci)], arrayminus=[r.loc[m, met] - lo for m, (lo, hi) in zip(pick, ci)], color=C.MUTED, thickness=1),
                                 hovertemplate="%{x}<br>" + met + " %{y:.3f}<extra></extra>"))
        fig.update_layout(barmode="group", title="At the max-F1 operating point (95% intervals)", yaxis_title="Score", yaxis_range=[0, 1.02], bargap=.25)
        st.plotly_chart(C.style(fig, 380), width="stretch", config=C.PLOT_CFG)
    C.provenance(D.REG["pr_curves"][0], D.REG["rules"][0], D.REG["ens_summary"][0])
    rf, best_det = es.loc["rf", "pr_auc_pooled"], max(es.loc[m, "pr_auc_pooled"] for m in ("if", "eif", "rrcf"))
    C.callout("info", "How to read this.", f"Guessing gives PR-AUC {base:.3f}. The detectors reach {es.loc[['if','eif','rrcf'],'pr_auc_pooled'].min():.2f}-{best_det:.2f}: they rank unusual rows well (ROC-AUC about 0.91-0.92) but many flagged rows are not failures. "
              f"The supervised Random Forest reaches {rf:.2f} because it learns from failure labels. The two kinds are not a like-for-like contest: the detectors never see failure labels while learning what normal looks like.")
    t = pd.DataFrame({"Model": [C.MODEL_FULL[m] for m in D.MODELS], "PR-AUC": [es.loc[m, "pr_auc_pooled"] for m in D.MODELS], "ROC-AUC": [es.loc[m, "roc_auc_pooled"] for m in D.MODELS],
                      "Precision": [r.loc[m, "precision"] for m in D.MODELS], "Recall": [r.loc[m, "recall"] for m in D.MODELS], "F1": [r.loc[m, "f1"] for m in D.MODELS],
                      "Alerts / 1000 rows": [r.loc[m, "alerts_per_1000"] for m in D.MODELS], "False alarms": [int(r.loc[m, "fp"]) for m in D.MODELS], "Missed failures": [int(r.loc[m, "fn"]) for m in D.MODELS]})
    with st.expander("Numbers behind the charts"):
        st.dataframe(t.style.format({c: "{:.3f}" for c in ("PR-AUC", "ROC-AUC", "Precision", "Recall", "F1")} | {"Alerts / 1000 rows": "{:.1f}"}), hide_index=True, width="stretch")
    with st.expander("Did combining the four models help? (Phase 1: no)"):
        e = es_all = d["ens_summary"].copy(); e["kind"] = np.where(e.group == "single", "single model", "ensemble")
        e = e.sort_values("pr_auc_pooled")
        fig = go.Figure(go.Bar(x=e.pr_auc_pooled, y=e.method, orientation="h", marker_color=np.where(e.kind == "single model", C.MODEL_COLOR["rf"], "#566073"),
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>")); fig.update_layout(title="Pooled PR-AUC: single models (orange) vs ensembles (grey)", xaxis_title="PR-AUC", yaxis_title="")
        st.plotly_chart(C.style(fig, 460, False), width="stretch", config=C.PLOT_CFG)
        st.caption("No ensemble beat the Random Forest alone, so the four models are kept independent. Ensembles are shown only as a negative result.")

def _locked():
    C.tier_badge("locked")
    m, ci = C.need(D.REG, "s5_main", "s5_ci").values()
    s = m[(m.config == "s5") & m.model.isin(D.MODELS)].set_index("model"); n_fail = int(s.loc["rf", "tp"] + s.loc["rf", "fn"]); n = int(s.loc["rf", ["tp", "fp", "fn", "tn"]].sum())
    cols = st.columns(4)
    for c, k in zip(cols, D.MODELS):
        C.kpi(c, f'<span style="color:{C.MODEL_COLOR[k]}">●</span> {C.MODEL_FULL[k]}', C.fmt(s.loc[k, "pr_auc"]), f"PR-AUC · F1 {C.fmt(s.loc[k, 'f1'])} · ROC {C.fmt(s.loc[k, 'roc_auc'])}")
    st.write("")
    a, b = st.columns(2)
    c5 = ci[(ci.config == "s5") & (ci.metric == "pr_auc")].set_index("model")
    fig = go.Figure(go.Bar(x=[C.MODEL_LABEL[k] for k in D.MODELS], y=[s.loc[k, "pr_auc"] for k in D.MODELS], marker_color=[C.MODEL_COLOR[k] for k in D.MODELS],
                           error_y=dict(type="data", symmetric=False, array=[c5.loc[k, "ci_high"] - s.loc[k, "pr_auc"] for k in D.MODELS], arrayminus=[s.loc[k, "pr_auc"] - c5.loc[k, "ci_low"] for k in D.MODELS], color=C.MUTED),
                           hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    fig.add_hline(y=n_fail / n, line_dash="dot", line_color=C.MUTED)
    fig.update_layout(title=f"Locked set: PR-AUC, 95% interval (dotted = chance {n_fail / n:.3f})", yaxis_title="PR-AUC", yaxis_range=[0, 1.02]); a.plotly_chart(C.style(fig, 360, False), width="stretch", config=C.PLOT_CFG)
    ev = m[m.model.isin(D.MODELS) & m.config.isin(["base", "s4", "s5"])]; labs = {"base": "Original", "s4": "Stage 4", "s5": "Stage 5 (final)"}
    fig = go.Figure()
    for k in D.MODELS:
        g = ev[ev.model == k].set_index("config").loc[["base", "s4", "s5"]]
        fig.add_trace(go.Scatter(x=[labs[c] for c in g.index], y=g.pr_auc, mode="lines+markers", name=C.MODEL_LABEL[k], line=dict(color=C.MODEL_COLOR[k], width=2.4), marker=dict(size=9)))
    fig.update_layout(title="How the same models improved across stages", yaxis_title="PR-AUC", yaxis_range=[0, 1.02]); b.plotly_chart(C.style(fig, 360), width="stretch", config=C.PLOT_CFG)
    C.provenance(D.REG["s5_main"][0], D.REG["s5_ci"][0])
    C.callout("note", "Why this is history only.", f"{n:,} locked test rows with {n_fail} failures. Thresholds were chosen on development data, not on these rows. The original configuration scored far lower; Stage 4 and 5 changed features and thresholds (details are in the Stage 4 and 5 reports). The ranking RF > RRCF > EIF ~ IF agrees with the development cross-validation tier.")
