"""AI4I page 2: which failure types are found, the cost in false alarms, and the tool-wear (TWF) investigation."""
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from stage6.dashboard import core as C, ai4i_data as D

RULE_NAME = {"max_f1": "balanced (max F1)", "max_f2": "recall-leaning (max F2)", "max_f0.5": "precision-leaning (max F0.5)", "budget_2pct": "alert budget 2%", "budget_5pct": "alert budget 5%",
             "recall>=0.8": "recall at least 0.8", "recall>=0.9": "recall at least 0.9", "precision>=0.5": "precision at least 0.5", "cost_FN10": "cost: miss = 10 false alarms", "cost_FN50": "cost: miss = 50 false alarms"}

def render():
    C.page_header("Failure types and tool wear", "Which kinds of failure each model finds, what it costs in false alarms, and why tool-wear failures (TWF) stay hard.", "ai4i")
    d = C.need(D.REG, "per_type", "rules", "twf_counts", "twf_hazard", "twf_models", "twf_band", "twf_bench")
    C.tier_badge("dev")
    tab_a, tab_b = st.tabs(["Failure types and false alarms", "Tool-wear failures (TWF)"])
    with tab_a:
        st.subheader("Recall by failure type")
        pt = d["per_type"]; pt = pt[pt.method.isin(["IF", "EIF", "RRCF", "RF"])]; types = [t for t in D.FAILURE_TYPES if t in set(pt.type)]
        fig = go.Figure()
        for m in D.MODELS:
            g = pt[pt.method == m.upper()].set_index("type").reindex(types)
            fig.add_trace(go.Bar(name=C.MODEL_LABEL[m], x=[D.TYPE_NAME[t] for t in types], y=g.recall, marker_color=C.MODEL_COLOR[m], customdata=np.stack([g.detected, g.n], 1),
                                 hovertemplate="%{x}<br>" + C.MODEL_LABEL[m] + ": found %{customdata[0]} of %{customdata[1]} (%{y:.0%})<extra></extra>"))
        fig.update_layout(barmode="group", yaxis_title="Share of failures found", yaxis_tickformat=".0%", yaxis_range=[0, 1.02], bargap=.25, title="Share of each failure type found at the max-F1 operating point")
        st.plotly_chart(C.style(fig, 380), width="stretch", config=C.PLOT_CFG); C.provenance(D.REG["per_type"][0])
        C.callout("info", "Reading the chart.", "Power (PWF) and overstrain (OSF) failures are found well because the dataset defines them by simple rules on a few sensors. Tool-wear (TWF) failures are the hardest for three of the four models (EIF, RRCF and RF; IF finds them about as rarely as heat failures), "
                  "and RNF (random failures) are found by none, as expected from how the dataset was built.")
        st.subheader("Recall versus false-alarm load")
        sel = st.multiselect("Models", list(D.MODELS), default=list(D.MODELS), format_func=C.MODEL_LABEL.get, key="fail_models")
        rules = d["rules"]; rules = rules[rules.model.isin(sel)]
        fig = go.Figure()
        for m in sel:
            g = rules[rules.model == m]
            g = g.sort_values("alerts_per_1000")
            fig.add_trace(go.Scatter(x=g.alerts_per_1000, y=g.recall, mode="lines+markers", name=C.MODEL_LABEL[m], marker=dict(size=9, color=C.MODEL_COLOR[m], line=dict(width=1, color=C.BG)), line=dict(color=C.MODEL_COLOR[m], width=1.4, dash={"if": "solid", "eif": "dash", "rrcf": "dot", "rf": "solid"}[m]),
                                     customdata=np.stack([g.rule.map(RULE_NAME), g.precision], 1), hovertemplate="%{customdata[0]}<br>alerts per 1000 rows: %{x:.0f}<br>recall %{y:.2f} · precision %{customdata[1]:.2f}<extra>" + C.MODEL_LABEL[m] + "</extra>"))
        fig.update_layout(title="Each marker = one rule for choosing the alert threshold (hover for the rule)", xaxis_title="Alerts per 1,000 rows (false-alarm load)", yaxis_title="Recall (failures found)", yaxis_range=[0, 1.02])
        st.plotly_chart(C.style(fig, 400), width="stretch", config=C.PLOT_CFG); C.provenance(D.REG["rules"][0])
        st.caption("Each marker is a different rule for setting the alert threshold. Moving right means more alerts; a good model gets high recall at few alerts. The base failure rate is about 34 failures per 1,000 rows, so 100 alerts per 1,000 rows is roughly three alerts for every real failure even at perfect recall.")
    with tab_b:
        st.subheader("Tool-wear failures (TWF): a limit of this dataset")
        cnt = d["twf_counts"].set_index("quantity").value; haz = d["twf_hazard"]; bench = d["twf_bench"].set_index("benchmark"); tm = d["twf_models"].set_index("model")
        c = st.columns(4)
        C.kpi(c[0], "TWF rows (development)", f"{int(cnt['TWF rows'])}", f"{cnt['TWF base rate']:.2%} of 7,000 rows"); C.kpi(c[1], "TWF share of all failures", f"{cnt['TWF share of all failures']:.0%}", "13.9% = 33 of 237")
        first = haz[haz.twf > 0].iloc[0]; C.kpi(c[2], "First wear bin with a TWF", str(first.wbin), "none below tool wear 200"); C.kpi(c[3], "Best model TWF PR-AUC", C.fmt(tm.loc[["IF", "EIF", "RRCF", "RF"], "twf_pr_auc"].max()), f"wear-only benchmark {C.fmt(bench.loc['wear_logistic', 'pr_auc'])}")
        st.write(""); a, b = st.columns(2)
        fig = go.Figure(go.Bar(x=haz.wbin, y=haz.twf_rate, marker_color=C.ACCENT["ai4i"], error_y=dict(type="data", symmetric=False, array=haz.rate_ci_hi - haz.twf_rate, arrayminus=haz.twf_rate - haz.rate_ci_lo, color=C.MUTED),
                               customdata=np.stack([haz.twf, haz.rows], 1), hovertemplate="tool wear %{x}<br>%{customdata[0]} TWF in %{customdata[1]} rows (%{y:.1%})<extra></extra>"))
        fig.update_layout(title="TWF rate by tool-wear bin (exact 95% intervals)", xaxis_title="Tool wear (min)", yaxis_title="Share of rows that are TWF", yaxis_tickformat=".0%"); a.plotly_chart(C.style(fig, 360, False), width="stretch", config=C.PLOT_CFG)
        names = ["IF", "EIF", "RRCF", "RF", "wear-only logistic (benchmark)"]; g = tm.loc[names]
        fig = go.Figure(go.Bar(y=["IF", "EIF", "RRCF", "RF", "Wear-only benchmark"], x=g.twf_pr_auc, orientation="h", marker_color=[C.MODEL_COLOR["if"], C.MODEL_COLOR["eif"], C.MODEL_COLOR["rrcf"], C.MODEL_COLOR["rf"], "#8d9bb0"],
                               error_x=dict(type="data", symmetric=False, array=g.twf_pr_auc_ci_hi - g.twf_pr_auc, arrayminus=g.twf_pr_auc - g.twf_pr_auc_ci_lo, color=C.MUTED), hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.add_vline(x=float(cnt["TWF base rate"]), line_dash="dot", line_color=C.MUTED)
        fig.update_layout(title="TWF-only PR-AUC, 95% interval (dotted = chance 0.005)", xaxis_title="PR-AUC for TWF rows", yaxis=dict(autorange="reversed")); b.plotly_chart(C.style(fig, 360, False), width="stretch", config=C.PLOT_CFG)
        C.provenance(D.REG["twf_hazard"][0], D.REG["twf_models"][0], D.REG["twf_counts"][0])
        C.callout("warn", "What this shows.", "TWF rows only occur once tool wear is 200 or more, but even there only about 4-17% of rows fail, and in that region nothing but tool wear separates failing from healthy rows. "
                  "A simple score from tool wear alone reaches PR-AUC 0.126 (an empirical benchmark on this data, not an absolute limit); the four models score 0.014-0.033, significantly below it. "
                  "So the dataset itself, not just the models, limits TWF detection.")
        with st.expander("Share of TWF rows flagged, and false alarms, by tool-wear band"):
            band = d["twf_band"]; band = band.assign(model=band.model.str.upper()); rows = []
            for wb, g in band.groupby("wear_band", sort=False):
                g = g.set_index("model"); rows.append({"Tool-wear band": wb, "TWF rows": int(g.twf_rows.iloc[0]), "Healthy rows": int(g.healthy_rows.iloc[0]),
                                                       **{f"{m} flags TWF": f"{int(g.loc[m, 'twf_flagged'])}" for m in ("IF", "EIF", "RRCF", "RF") if m in g.index},
                                                       **{f"{m} false alarm rate": f"{g.loc[m, 'healthy_alarm_rate']:.1%}" for m in ("IF", "EIF", "RRCF", "RF") if m in g.index}})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("TWF rows flagged by each model at its clean threshold, out of the TWF rows in the band (no TWF rows exist below 200).")
