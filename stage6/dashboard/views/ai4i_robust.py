"""AI4I page 4: robustness to sensor problems and distribution shift (development cross-validation, 3 folds for the perturbations)."""
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from stage6.dashboard import core as C, ai4i_data as D

FAM = {"noise": "Sensor noise", "missing_random": "Random missing values", "missing_sensor": "One sensor missing", "bias": "Sensor bias (drift)", "gain": "Sensor gain error"}
SHIFT = {"speed_tilt_-1": "Slower speeds (mild)", "speed_tilt_-2": "Slower speeds (strong)", "typeH_x5": "5x more high-quality (H) products", "wear_tilt_+1": "More worn tools (mild)", "wear_tilt_+2": "More worn tools (strong)"}

def render():
    C.page_header("Robustness", "What happens to each model when sensors misbehave or the mix of products changes.", "ai4i")
    d = C.need(D.REG, "robust_family", "robust_scen", "robust_rank", "rrcf_repeat", "shift_cov", "shift_wear")
    C.tier_badge("dev")
    rk = d["robust_rank"].set_index("model")
    tab_a, tab_b = st.tabs(["Sensor problems", "Changed operating conditions"])
    with tab_a:
        fam = d["robust_family"]; fams = [f for f in FAM if f in set(fam.family)]
        f = st.radio("Problem type", fams, horizontal=True, format_func=FAM.get, key="rob_family")
        g = fam[fam.family == f].set_index("model").reindex(list(D.MODELS)); a, b = st.columns(2)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=[C.MODEL_LABEL[m] for m in D.MODELS], y=g.mean_pr_auc_retained, name="Average", marker_color=[C.MODEL_COLOR[m] for m in D.MODELS], hovertemplate="%{x}: keeps %{y:.0%} on average<extra></extra>"))
        fig.add_trace(go.Scatter(x=[C.MODEL_LABEL[m] for m in D.MODELS], y=g.worst_pr_auc_retained, name="Worst setting", mode="markers", marker=dict(symbol="diamond", size=13, color=C.TEXT, line=dict(width=1, color=C.BG)), hovertemplate="%{x}: worst case keeps %{y:.0%}<extra></extra>"))
        fig.add_hline(y=1, line_dash="dot", line_color=C.MUTED); fig.update_layout(title=f"{FAM[f]}: share of clean PR-AUC kept", yaxis_tickformat=".0%", yaxis_title="PR-AUC kept (100% = unchanged)", yaxis_range=[0, max(1.1, float(g.mean_pr_auc_retained.max()) + .1)])
        a.plotly_chart(C.style(fig, 360), width="stretch", config=C.PLOT_CFG)
        s = d["robust_scen"]; s = s[s.family == f]; fig = go.Figure()
        for m in D.MODELS:
            h = s[s.model == m]; fig.add_trace(go.Scatter(x=h.scenario, y=h.pr_auc_retained, mode="lines+markers", name=C.MODEL_LABEL[m], line=dict(color=C.MODEL_COLOR[m], width=2.2), marker=dict(size=8)))
        fig.add_hline(y=1, line_dash="dot", line_color=C.MUTED); fig.update_layout(title="Each tested setting", yaxis_tickformat=".0%", yaxis_title="PR-AUC retained", xaxis_title="")
        b.plotly_chart(C.style(fig, 360), width="stretch", config=C.PLOT_CFG); C.provenance(D.REG["robust_family"][0], D.REG["robust_scen"][0])
        t = rk.loc[list(D.MODELS)]
        C.callout("warn", "Higher clean score does not mean more robust.", f"Random Forest has the best clean PR-AUC ({t.loc['rf', 'clean_pr_auc']:.2f}) but keeps the least of it on average ({t.loc['rf', 'mean_pr_auc_retained']:.0%}); "
                  f"EIF keeps the most ({t.loc['eif', 'mean_pr_auc_retained']:.0%}). RRCF's false-alarm load grows most (+{t.loc['rrcf', 'mean_d_alerts_per_1000']:.0f} alerts per 1,000 rows on average). Perturbations used 13 settings on 3 of the 5 folds, so treat small gaps as noise.")
        with st.expander("Ranking table"):
            tt = t.reset_index()[["model", "clean_pr_auc", "mean_pr_auc_retained", "worst_pr_auc_retained", "worst_scenario", "mean_d_alerts_per_1000"]]; tt["model"] = tt.model.map(C.MODEL_FULL)
            st.dataframe(tt.rename(columns={"model": "Model", "clean_pr_auc": "Clean PR-AUC", "mean_pr_auc_retained": "Kept on average", "worst_pr_auc_retained": "Kept in worst setting", "worst_scenario": "Worst setting", "mean_d_alerts_per_1000": "Extra alerts / 1000"}).style.format({"Clean PR-AUC": "{:.3f}", "Kept on average": "{:.0%}", "Kept in worst setting": "{:.0%}", "Extra alerts / 1000": "{:+.0f}"}), hide_index=True, width="stretch")
    with tab_b:
        sc = d["shift_cov"]; shifts = [x for x in SHIFT if x in set(sc["shift"])]
        z = np.array([[float(sc[(sc.model == m) & (sc["shift"] == x)].d_pr_auc.iloc[0]) for x in shifts] for m in D.MODELS])
        fig = go.Figure(go.Heatmap(z=z, x=[SHIFT[x] for x in shifts], y=[C.MODEL_LABEL[m] for m in D.MODELS], colorscale=[[0, C.BAD], [.5, C.PANEL], [1, "#7E9FD0"]], zmid=0, text=np.round(z, 3), texttemplate="%{text:+.2f}", hovertemplate="%{y} · %{x}<br>change in PR-AUC %{z:+.3f}<extra></extra>", colorbar=dict(title="Δ PR-AUC")))
        fig.update_layout(title="Change in PR-AUC when the test mix is re-weighted", yaxis_autorange="reversed"); a, b = st.columns([3, 2]); a.plotly_chart(C.style(fig, 340, False), width="stretch", config=C.PLOT_CFG)
        w = d["shift_wear"].set_index("model").reindex(list(D.MODELS)); fig = go.Figure()
        fig.add_trace(go.Bar(name="Trained on all wear levels", x=[C.MODEL_LABEL[m] for m in D.MODELS], y=w.pr_auc_full_train, marker_color="#8d9bb0")); fig.add_trace(go.Bar(name="Trained on low wear only", x=[C.MODEL_LABEL[m] for m in D.MODELS], y=w.pr_auc_low_wear_train, marker_color="#E0A526"))
        fig.update_layout(barmode="group", title="Tested on high-wear tools", yaxis_title="PR-AUC", yaxis_range=[0, 1]); b.plotly_chart(C.style(fig, 340), width="stretch", config=C.PLOT_CFG)
        C.provenance(D.REG["shift_cov"][0], D.REG["shift_wear"][0])
        C.callout("note", "Caution with shifts.", "Re-weighting the test rows changes the share of failures as well as the conditions, and PR-AUC rises or falls with the failure share, so a positive value is not necessarily better behaviour. The clearest result is the right-hand chart: models trained only on low-wear tools lose accuracy on high-wear tools, most strongly the Random Forest.")
        rp = d["rrcf_repeat"]; st.caption(f"Computational note: RRCF scores depend on the order in which rows are inserted. Scoring the same rows twice gave a rank correlation of about {rp.spearman.mean():.2f} between runs, so small RRCF differences are not meaningful.")
