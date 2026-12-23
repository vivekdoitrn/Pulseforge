"""NASA page 2: how well the four model types find worn tools on unseen cases (leave-one-case-out)."""
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from stage6.dashboard import core as C, nasa_data as D

def _color(m): return C.MODEL_COLOR.get(m) or C.BASELINE_COLOR.get(m, "#566073")

def render():
    C.page_header("Tool-wear results", "Can the models flag worn tools on cases they have never seen? Every number comes from leave-one-case-out testing.", "nasa")
    d = C.need(D.REG, "main", "chance", "paired", "per_case", "pooling", "scores", "prev_diag")
    thr = st.radio("Worn threshold (VB)", list(D.THRESHOLDS), index=1, horizontal=True, format_func=lambda t: f"{t} mm" + ("  (main)" if t == 0.3 else "  (sensitivity)"))
    show_base = st.toggle("Show baselines (run order, operating conditions)", value=True)
    M = d["main"]; M = M[M.threshold_mm == thr].set_index("model"); CH = d["chance"]; CH = CH[CH.threshold_mm == thr].set_index("model"); chance = float(CH.chance_pr_auc_worn_share.iloc[0])
    shown = list(D.MODELS) + (list(D.BASELINES) if show_base else [])
    tab_a, tab_b, tab_c = st.tabs(["Scores", "Are the differences real?", "Where the models succeed and fail"])
    with tab_a:
        c = st.columns(4)
        for col, m in zip(c, D.MODELS): C.kpi(col, f'<span style="color:{_color(m)}">●</span> {D.LABEL[m]}', C.fmt(M.loc[m, "pr_auc"]), f"PR-AUC · ROC {C.fmt(M.loc[m, 'roc_auc'])} · chance {chance:.2f}")
        st.write(""); a, b = st.columns(2)
        fig = go.Figure(go.Bar(x=[D.LABEL[m] for m in shown], y=[M.loc[m, "pr_auc"] for m in shown], marker_color=[_color(m) for m in shown],
                               error_y=dict(type="data", symmetric=False, array=[M.loc[m, "pr_auc_ci_hi"] - M.loc[m, "pr_auc"] for m in shown], arrayminus=[M.loc[m, "pr_auc"] - M.loc[m, "pr_auc_ci_lo"] for m in shown], color=C.MUTED),
                               hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
        fig.add_hline(y=chance, line_dash="dot", line_color=C.TEXT)
        fig.update_layout(title=f"PR-AUC, 95% case-level interval (dotted = chance {chance:.3f})", yaxis_title="PR-AUC", yaxis_range=[0, 1.05]); a.plotly_chart(C.style(fig, 380, False), width="stretch", config=C.PLOT_CFG)
        fig = go.Figure(go.Bar(x=[D.LABEL[m] for m in shown], y=[M.loc[m, "roc_auc"] for m in shown], marker_color=[_color(m) for m in shown],
                               error_y=dict(type="data", symmetric=False, array=[M.loc[m, "roc_auc_ci_hi"] - M.loc[m, "roc_auc"] for m in shown], arrayminus=[M.loc[m, "roc_auc"] - M.loc[m, "roc_auc_ci_lo"] for m in shown], color=C.MUTED), hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
        fig.add_hline(y=.5, line_dash="dot", line_color=C.TEXT)
        fig.update_layout(title="ROC-AUC, 95% case-level interval (dotted = chance 0.5)", yaxis_title="ROC-AUC", yaxis_range=[0, 1.05]); b.plotly_chart(C.style(fig, 380, False), width="stretch", config=C.PLOT_CFG)
        C.provenance(D.REG["main"][0], D.REG["chance"][0])
        rf, det = M.loc["rf", "pr_auc"], [M.loc[m, "pr_auc"] for m in ("if", "eif", "rrcf")]; ro = M.loc["run_order", "pr_auc"]
        est = [m for m in ("if", "eif", "rrcf") if CH.loc[m, "lo"] > 0]; notest = [m for m in ("if", "eif", "rrcf") if m not in est]
        detector_txt = (f"the three healthy-only detectors score {min(det):.2f}-{max(det):.2f}. " +
                        (f"{', '.join(D.LABEL[m] for m in est)} {'is' if len(est) == 1 else 'are'} above chance with the 95% interval excluding zero. " if est else "") +
                        (f"For {', '.join(D.LABEL[m] for m in notest)} the point estimate is above chance ({', '.join(f'{CH.loc[m, 'pr_auc_minus_chance']:+.2f}' for m in notest)}) but the interval includes zero, so above-chance performance is not established. " if notest else ""))
        PP = d["paired"]; PP = PP[(PP.threshold_mm == thr) & (PP.model_a == "rf") & (PP.model_b == "run_order")]
        rf_vs_ro = bool(len(PP)) and float(PP.pr_lo.iloc[0]) > 0
        ro_txt = (f"A trivial baseline that only knows how many runs the tool has already done scores {ro:.2f}; " +
                  (f"the Random Forest is above it in the paired comparison, but only narrowly (the interval of the difference starts at {float(PP.pr_lo.iloc[0]):+.3f}), and this baseline is strong: tool usage alone already predicts wear well. " if rf_vs_ro else "the Random Forest is not shown to beat it (the paired interval includes zero), so these sensors are not shown to add beyond tool usage. "))
        C.callout("info", "Reading this.", f"At {thr} mm, {M.loc['rf', 'worn_runs']:.0f} of {M.loc['rf', 'runs']:.0f} evaluated runs are worn. The Random Forest (supervised) scores PR-AUC {rf:.2f}; {detector_txt}{ro_txt}With only 16 cases the intervals are wide.")
    with tab_b:
        a, b = st.columns(2)
        P = d["paired"]; P = P[(P.threshold_mm == thr) & (P.model_b != "prevalence") & (P.model_a != "prevalence")].copy()
        P["pair"] = P.model_a.map(D.LABEL) + " − " + P.model_b.map(D.LABEL); P = P.sort_values("pr_auc_diff")
        fig = go.Figure(go.Scatter(x=P.pr_auc_diff, y=P.pair, mode="markers", marker=dict(size=10, color=[C.GOOD if lo > 0 else (C.BAD if hi < 0 else "#8d9bb0") for lo, hi in zip(P.pr_lo, P.pr_hi)]),
                                   error_x=dict(type="data", symmetric=False, array=P.pr_hi - P.pr_auc_diff, arrayminus=P.pr_auc_diff - P.pr_lo, color=C.MUTED), hovertemplate="%{y}<br>difference %{x:+.3f}<extra></extra>"))
        fig.add_vline(x=0, line_color=C.TEXT); fig.update_layout(title="Paired difference in PR-AUC (95% interval)", xaxis_title="Difference (green = A clearly better)", yaxis_title=""); a.plotly_chart(C.style(fig, 380, False), width="stretch", config=C.PLOT_CFG)
        CC = d["chance"]; CC = CC[(CC.threshold_mm == thr) & CC.model.isin(list(D.MODELS) + list(D.BASELINES))].copy(); CC["name"] = CC.model.map(D.LABEL); CC = CC.sort_values("pr_auc_minus_chance")
        fig = go.Figure(go.Scatter(x=CC.pr_auc_minus_chance, y=CC.name, mode="markers", marker=dict(size=10, color=[C.GOOD if lo > 0 else "#8d9bb0" for lo in CC.lo]), error_x=dict(type="data", symmetric=False, array=CC.hi - CC.pr_auc_minus_chance, arrayminus=CC.pr_auc_minus_chance - CC.lo, color=C.MUTED),
                                   hovertemplate="%{y}<br>PR-AUC minus chance %{x:+.3f}<extra></extra>"))
        fig.add_vline(x=0, line_color=C.TEXT); fig.update_layout(title="PR-AUC above chance (95% interval)", xaxis_title="PR-AUC minus chance (green = above chance)", yaxis_title=""); b.plotly_chart(C.style(fig, 380, False), width="stretch", config=C.PLOT_CFG)
        C.provenance(D.REG["paired"][0], D.REG["chance"][0])
    with tab_c:
        view = st.radio("View", ["Per-case ROC-AUC", "Score against measured wear"], horizontal=True, label_visibility="collapsed")
        if view.startswith("Per"): _per_case(d, thr)
        else: _scatter(d, thr)
    with st.expander("Technical notes: the train-prevalence baseline and score pooling"):
        pdg = d["prev_diag"].set_index("item").value; k = {i: pdg[i] for i in pdg.index}
        st.markdown(f"- **Chance level.** PR-AUC of a score with no information equals the share of worn runs: **{chance:.3f}** at {thr} mm.\n"
                    f"- **Why the 'train-prevalence' baseline is hidden.** It outputs the worn share of the training cases, which differs by held-out case. When a heavily worn case is held out the training share is lower, so it ranks backwards (correlation {[v for i, v in k.items() if i.startswith('correlation')][0]:+.2f}) and scores below chance "
                    f"(PR-AUC {[v for i, v in k.items() if i.startswith('PR-AUC measured')][0]:.3f} at 0.3 mm). That is an artifact of leave-one-case-out, not a measure of guessing.\n"
                    "- **Pooling.** Metrics pool the held-out scores of 16 fold models. For the unsupervised detectors a scale mismatch between folds could lower the pooled values; the per-case check below neither proves nor excludes it.")
        pk = d["pooling"]; pk = pk[(pk.threshold_mm == thr) & pk.model.isin(D.MODELS)].assign(model=lambda x: x.model.map(D.LABEL))
        st.dataframe(pk[["model", "pooled_roc_auc", "per_case_median", "per_case_mean", "cases"]].rename(columns={"model": "Model", "pooled_roc_auc": "Pooled ROC-AUC", "per_case_median": "Per-case median", "per_case_mean": "Per-case mean", "cases": "Cases"}).style.format({"Pooled ROC-AUC": "{:.3f}", "Per-case median": "{:.3f}", "Per-case mean": "{:.3f}"}), hide_index=True, width="stretch")
    C.callout("warn", "What this does not show.", "Only 16 tools and two materials; the worn label is a threshold chosen by the project on measured wear; runs without a wear measurement are not evaluated. The result says nothing about other machines, remaining useful life, real-time monitoring or industrial use, and it is not compared with AI4I.")

def _per_case(d, thr):
    p = d["per_case"]; p = p[(p.threshold_mm == thr) & p.model.isin(list(D.MODELS) + ["run_order"])]
    z = p.pivot(index="model", columns="case", values="roc_auc").reindex(list(D.MODELS) + ["run_order"]); mat = p.drop_duplicates("case").set_index("case").material.reindex(z.columns)
    fig = go.Figure(go.Heatmap(z=z.values, x=[f"{c}<br>{'CI' if mat[c] == 1 else 'ST'}" for c in z.columns], y=[D.LABEL[m] for m in z.index], zmin=0, zmax=1, colorscale=[[0, C.BAD], [.5, C.PANEL], [1, C.ACCENT["nasa"]]], zmid=.5,
                               text=np.where(np.isnan(z.values), "", np.round(z.values, 2).astype(str)), texttemplate="%{text}", hovertemplate="%{y} · case %{x}<br>ROC-AUC %{z:.2f}<extra></extra>", colorbar=dict(title="ROC-AUC")))
    fig.update_layout(title="ROC-AUC inside each held-out case (blank = case has only one class)", xaxis_title="Case (CI = cast iron, ST = steel)", yaxis_autorange="reversed"); st.plotly_chart(C.style(fig, 330, False), width="stretch", config=C.PLOT_CFG)
    st.caption("Each cell rests on only a handful of runs. Run order is perfect inside every case because wear never decreases with use; the sensor-based models are less consistent, the detectors most of all.")

def _scatter(d, thr):
    m = st.radio("Model", list(D.MODELS) + ["run_order"], horizontal=True, format_func=D.LABEL.get, key="nasa_scatter_model")
    s = d["scores"]; s = s[(s.threshold_mm == thr) & (s.model == m)]
    fig = go.Figure()
    for mat, col in ((1, "#7E9FD0"), (2, "#E3A15A")):
        g = s[s.material == mat]; fig.add_trace(go.Scatter(x=g.VB, y=g.score, mode="markers", name=D.MATERIAL[mat], marker=dict(size=8, color=col, line=dict(width=.5, color=C.BG)), customdata=g.case, hovertemplate=f"{D.MATERIAL[mat]} · case %{{customdata}}<br>VB %{{x:.2f}} mm<br>score %{{y:.3f}}<extra></extra>"))
    fig.add_vline(x=thr, line_color=C.TEXT, line_dash="dot", annotation_text=f"worn ≥ {thr} mm", annotation_font_color=C.MUTED)
    fig.add_hline(y=float(s.decision_threshold.median()), line_color=C.BAD, line_dash="dot", annotation_text="median decision threshold", annotation_font_color=C.MUTED, annotation_position="bottom right")
    fig.update_layout(title=f"{D.LABEL[m]}: held-out score vs measured wear", xaxis_title="Measured VB (mm)", yaxis_title="Score (higher = more worn / unusual)"); st.plotly_chart(C.style(fig, 400), width="stretch", config=C.PLOT_CFG)
    st.caption("Scores come from models that never saw the plotted run's case. Thresholds differ slightly by fold, so the dotted line shows their median. Scores of different folds are not on identical scales.")
