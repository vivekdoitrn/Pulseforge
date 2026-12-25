"""PulseForge dashboard (Streamlit). Reads the files written by `python run_pipeline.py`.

Correctness first: every metric is computed on TEST rows only, from the saved predictions of the
model being shown. Thresholds are the ones chosen on training data; there is deliberately no
threshold slider, because re-tuning against test labels would be the leakage Stage 2 removed.

The data is synthetic and each row is a different product, so there is no time axis. This page
shows no RUL, lead time, MTBF or alarm.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("PULSEFORGE_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
FEATURES = ["AirTemp", "ProcessTemp", "RotSpeed", "Torque", "ToolWear"]   # the five raw sensors (always in the data)
MODELS = {  # key: (label, score column, prediction column, task)
    "if": ("Isolation Forest (IF)", "if_score", "if_prediction", "anomaly"),
    "eif": ("Extended Isolation Forest (EIF)", "eif_score", "eif_prediction", "anomaly"),
    "rrcf": ("Robust Random Cut Forest (RRCF)", "rrcf_score", "rrcf_prediction", "anomaly"),
    "rf": ("Random Forest (RF)", "rf_probability", "rf_prediction", "classification"),
}

st.set_page_config(page_title="PulseForge", layout="wide")
st.title("PulseForge: machine anomaly detection and failure classification")

# ---------------------------------------------------------------- load outputs
needed = ["consolidated_results.csv", "run_summary.json", "model_comparison.csv"]
missing = [n for n in needed if not (OUT / n).exists()]
if missing:
    st.error(f"Result files not found in {OUT}: {', '.join(missing)}. "
             "From the project folder run `python run_pipeline.py`, then reload this page.")
    st.stop()


@st.cache_data
def load(out_dir: str, stamp: float):
    d = Path(out_dir)
    df = pd.read_csv(d / "consolidated_results.csv")
    summary = json.loads((d / "run_summary.json").read_text(encoding="utf-8"))
    metrics = {}
    for k in MODELS:
        p = d / f"{k}_metrics.json"
        if p.exists():
            metrics[k] = json.loads(p.read_text(encoding="utf-8"))
    shap_vals = pd.read_csv(d / "rf_shap_values.csv") if (d / "rf_shap_values.csv").exists() else None
    shap_sum = pd.read_csv(d / "rf_shap_summary.csv") if (d / "rf_shap_summary.csv").exists() else None
    shap_meta = (metrics.get("rf", {}).get("shap") or {})
    return df, summary, metrics, shap_vals, shap_sum, shap_meta


stamp = (OUT / "run_summary.json").stat().st_mtime
df, summary, metrics_json, shap_vals, shap_sum, shap_meta = load(str(OUT), stamp)
test = df[df["split"] == "test"].copy()
# Stage 5: the models may use derived columns (row-wise formulas of the five sensors, src/features.py). The consolidated file keeps
# only the five raw sensors, so the derived columns are recomputed here for display. No labels are involved.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features import add_engineered
test = add_engineered(test)


def available(key):
    """A model is usable only if it succeeded in the last run AND has predictions for every test row."""
    _, score, pred, _ = MODELS[key]
    return (summary["models"][key]["status"] in ("ok", "partial") and test[pred].notna().all()
            and test[score].notna().all())


avail = [k for k in MODELS if available(k)]


def test_metrics(key):
    """Metrics recomputed here from the saved TEST predictions (not copied from a JSON)."""
    _, score, pred, _ = MODELS[key]
    y = test["actual_failure"].astype(int).to_numpy()
    p = test[pred].astype(int).to_numpy()
    s = test[score].to_numpy()
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=prec, recall=rec, f1=f1,
                roc_auc=float(roc_auc_score(y, s)), pr_auc=float(average_precision_score(y, s)),
                flagged=int(p.sum()))


def threshold_of(key):
    return metrics_json.get(key, {}).get("threshold", {}).get("value")


def confusion_fig(m, pos_name):
    z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    fig = px.imshow(z, text_auto=True, color_continuous_scale="Blues",
                    x=[f"Not {pos_name}", pos_name], y=["Actual normal", "Actual failure"],
                    labels=dict(x="Model says", y="Truth", color="Rows"))
    fig.update_layout(height=320, coloraxis_showscale=False, margin=dict(t=20))
    return fig


def metric_row(m, flagged_word):
    c = st.columns(6)
    c[0].metric("Precision", f"{m['precision']:.3f}")
    c[1].metric("Recall", f"{m['recall']:.3f}")
    c[2].metric("F1", f"{m['f1']:.3f}")
    c[3].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    c[4].metric("PR-AUC", f"{m['pr_auc']:.3f}")
    c[5].metric(flagged_word, f"{m['flagged']:,}")


def score_hist(key, title):
    label, score, pred, _ = MODELS[key]
    d = test.assign(Truth=np.where(test["actual_failure"] == 1, "Actual failure", "Actual normal"))
    fig = px.histogram(d, x=score, color="Truth", nbins=60, barmode="overlay", opacity=0.65,
                       log_y=True, labels={score: title})
    thr = threshold_of(key)
    if thr is not None:
        fig.add_vline(x=thr, line_dash="dash", annotation_text="threshold (chosen on training data)")
    fig.update_layout(height=340, yaxis_title="Test rows (log scale)")
    return fig


def outcome_scatter(key, word_pos):
    _, _, pred, _ = MODELS[key]
    y, p = test["actual_failure"], test[pred].astype(int)
    outcome = np.select([(p == 1) & (y == 1), (p == 1) & (y == 0), (p == 0) & (y == 1)],
                        [f"True positive ({word_pos}, failed)", f"False alarm ({word_pos}, no failure)",
                         f"Missed failure (not {word_pos}, failed)"], default="True negative")
    d = test.assign(Outcome=outcome)
    d = d[d["Outcome"] != "True negative"]
    fig = px.scatter(d, x="RotSpeed", y="Torque", color="Outcome",
                     hover_data=["UDI", "AirTemp", "ProcessTemp", "ToolWear"], opacity=0.8)
    fig.update_layout(height=380)
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Controls")
st.sidebar.caption(f"Run id: {summary['run_id']}")
anomaly_choices = [k for k in ("if", "eif", "rrcf") if k in avail]
anomaly_key = st.sidebar.selectbox(
    "Anomaly detector (drives the Anomaly detection tab and the Row inspector)", anomaly_choices,
    format_func=lambda k: MODELS[k][0]) if anomaly_choices else None

tabs = st.tabs(["Overview", "Model comparison", "Anomaly detection", "Random Forest classification",
                "SHAP explainability", "Row inspector"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    st.warning(
        "**About the data.** AI4I 2020 is a *synthetic* dataset. Every row is a different product with its "
        "own readings, not repeated readings of one machine over time. So this dashboard makes **no** "
        "remaining-useful-life, lead-time or mean-time-between-failures claims. There is no time axis. The row "
        "order is not a time series, but it is not random either: some stretches of rows contain far more "
        "failures than others (a property of how the file was generated). The labels are largely produced by "
        "fixed rules on the sensor values, so results here say little about real machines.")
    s = summary["split"]
    c = st.columns(4)
    c[0].metric("Training rows", f"{s['n_train']:,}")
    c[1].metric("Test rows", f"{s['n_test']:,}")
    c[2].metric("Test failures", f"{s['n_test_failures']:,}")
    c[3].metric("Test failure rate", f"{s['n_test_failures'] / s['n_test']:.2%}")
    st.subheader("Model status in the last run")
    status = pd.DataFrame([{"Model": v["label"], "Task": v["task"], "Status": v["status"],
                            "Seconds": v.get("seconds"), "Message": v.get("error", "")}
                           for v in summary["models"].values()])
    st.dataframe(status, hide_index=True)
    if not summary.get("all_four_models_ran"):
        st.error("Not all four models ran successfully in the last run. Charts for the others are hidden or empty; "
                 "missing predictions are never shown as 'normal'.")
    st.markdown(
        "- **Isolation Forest, Extended Isolation Forest, Random Cut Forest** are *anomaly detectors*: trained "
        "only on normal rows, they flag unusual rows. A flag means *unusual*, not *will fail*. They are "
        "**semi-supervised**, not label-free: failure labels decide which training rows count as normal and "
        "where each alert threshold is set (on training data only).\n"
        "- **Random Forest** is a *classifier*: trained on the failure labels, it predicts failure for each row "
        "from its input features (Stage 5: the five sensors or simple formulas of them, e.g. temperature difference and power).\n"
        "- The four models are independent. None uses another's output and no combined prediction is made.\n"
        "- All metrics below use the 3,000 untouched test rows. Thresholds were chosen on training data only.")

# ---------------------------------------------------------------- comparison
with tabs[1]:
    st.subheader("All models on the same test rows")
    if not avail:
        st.info("No model has results yet.")
    else:
        rows = []
        for k in avail:
            m = test_metrics(k)
            rows.append({"Model": MODELS[k][0],
                         "Task": "Failure classification" if MODELS[k][3] == "classification" else "Anomaly detection",
                         "Threshold": threshold_of(k), **{n: m[n] for n in
                         ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "roc_auc", "pr_auc")}})
        table = pd.DataFrame(rows)
        st.dataframe(table.style.format({c: "{:.3f}" for c in
                     ["Threshold", "precision", "recall", "f1", "roc_auc", "pr_auc"]}), hide_index=True)
        st.caption(f"Baseline: flagging rows at random gives precision = failure rate = "
                   f"{test['actual_failure'].mean():.3f}, ROC-AUC = 0.5. Anomaly detectors never see failure "
                   "labels when learning; Random Forest does, so the two kinds are not a like-for-like contest.")
        long = table.melt(id_vars="Model", value_vars=["precision", "recall", "f1"], var_name="Metric")
        st.plotly_chart(px.bar(long, x="Model", y="value", color="Metric", barmode="group").update_layout(
            height=340, yaxis_title="Score (test set)"))
        col1, col2 = st.columns(2)
        roc, pr = go.Figure(), go.Figure()
        y = test["actual_failure"].astype(int)
        for k in avail:
            sc = test[MODELS[k][1]]
            fpr, tpr, _ = roc_curve(y, sc)
            prec, rec, _ = precision_recall_curve(y, sc)
            roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=MODELS[k][0]))
            pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=MODELS[k][0]))
        roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="random", line=dict(dash="dot")))
        roc.update_layout(height=340, title="ROC curves (test set)", xaxis_title="False positive rate",
                          yaxis_title="True positive rate")
        pr.update_layout(height=340, title="Precision-recall curves (test set)", xaxis_title="Recall",
                         yaxis_title="Precision")
        col1.plotly_chart(roc)
        col2.plotly_chart(pr)
        # consistency check against the numbers the model scripts saved
        for k in avail:
            saved = metrics_json.get(k, {}).get("test_metrics")
            if saved and (saved["tp"], saved["fp"], saved["fn"]) != tuple(test_metrics(k)[n] for n in ("tp", "fp", "fn")):
                st.error(f"{MODELS[k][0]}: dashboard counts differ from the saved metrics file. Re-run the pipeline.")

# ---------------------------------------------------------------- anomaly detection
with tabs[2]:
    if anomaly_key is None:
        st.info("No anomaly detector has results. Check the Overview tab for the reason.")
    else:
        label = MODELS[anomaly_key][0]
        st.subheader(f"{label}: unusual-row detection")
        st.caption("Flagged = unusual compared with normal rows. This is not the same as a failure prediction.")
        m = test_metrics(anomaly_key)
        metric_row(m, "Rows flagged")
        a, b = st.columns(2)
        a.plotly_chart(confusion_fig(m, "Flagged"))
        b.plotly_chart(score_hist(anomaly_key, "Anomaly score (higher = more unusual)"))
        st.markdown("**Flagged rows that were / were not real failures** (normal rows that were not flagged are hidden)")
        st.plotly_chart(outcome_scatter(anomaly_key, "flagged"))
        notes = metrics_json.get(anomaly_key, {}).get("notes", [])
        for n in notes:
            st.caption(n)

# ---------------------------------------------------------------- random forest
with tabs[3]:
    if "rf" not in avail:
        st.info("Random Forest has no results. Check the Overview tab for the reason.")
    else:
        st.subheader("Random Forest: failure classification (supervised, separate from the anomaly detectors)")
        m = test_metrics("rf")
        metric_row(m, "Predicted failures")
        a, b = st.columns(2)
        a.plotly_chart(confusion_fig(m, "Predicted failure"))
        b.plotly_chart(score_hist("rf", "RF failure probability"))
        cw = (metrics_json["rf"].get("params") or {}).get("class_weight")
        st.caption(("The probability is a class-weighted vote share (the forest uses class_weight='balanced'), "
                    "not a calibrated chance of failure. " if cw == "balanced" else
                    "The forest is unweighted, so its probability is close to (but not guaranteed to be) a calibrated "
                    "chance of failure; see the Stage 4 and Stage 5 reports. ") +
                   "The threshold was chosen by cross-validation on "
                   f"training rows: {threshold_of('rf'):.3f}.")
        half = metrics_json["rf"].get("test_metrics_at_threshold_0.5")
        if half:
            st.caption(f"For reference, at the default 0.5 threshold: precision {half['precision']:.3f}, "
                       f"recall {half['recall']:.3f}, F1 {half['f1']:.3f}.")
        st.plotly_chart(outcome_scatter("rf", "predicted failure"))

# ---------------------------------------------------------------- SHAP
with tabs[4]:
    if shap_vals is None or shap_sum is None or shap_meta.get("status") != "ok":
        reason = shap_meta.get("error", "SHAP files not found") if shap_meta else "SHAP files not found"
        st.info(f"SHAP results are not available ({reason}).")
    else:
        st.subheader("What drives the Random Forest's failure predictions")
        st.info(f"**Unit: probability.** Each SHAP value is how much a sensor value moved the forest's predicted "
                f"failure probability for one row, on a 0 to 1 scale (not log-odds). For every row, base value "
                f"({shap_meta['base_value']:.2f}) + its SHAP values = the forest's probability (checked, max error "
                f"{shap_meta['additivity_max_abs_error']:.1e}). " + (
                    "The base is about 0.50, not the 3.4% failure rate, because the forest is class-weighted."
                    if ((metrics_json.get("rf") or {}).get("params") or {}).get("class_weight") == "balanced" else
                    "The base is the explainer's reference prediction for an unweighted forest, so it is near the "
                    "real failure rate."))
        bar = shap_sum.sort_values("mean_abs_shap")
        st.plotly_chart(px.bar(bar, x="mean_abs_shap", y="feature", orientation="h",
                               labels={"mean_abs_shap": "Mean |SHAP| over test rows (probability units)"}
                               ).update_layout(height=300, title="Global importance (failure class)"))
        rf_inputs = [c[5:] for c in shap_vals.columns if c.startswith("shap_") and c != "shap_base_value"]   # what the forest actually used
        feat = st.selectbox("Feature for dependence plot", rf_inputs, index=min(3, len(rf_inputs) - 1))
        dep = test.merge(shap_vals, on=["row_index", "UDI"])
        st.plotly_chart(px.scatter(dep, x=feat, y=f"shap_{feat}", color="actual_failure", opacity=0.6,
                                   labels={f"shap_{feat}": "SHAP value (probability units)"}
                                   ).update_layout(height=360, title=f"{feat}: value vs. effect on failure probability"))
        st.caption("Rankings can differ between SHAP variants and from the forest's built-in importance "
                   "(see rf_shap_summary.csv). They describe the model, not physical causes.")

# ---------------------------------------------------------------- row inspector
with tabs[5]:
    st.subheader("Inspect one test row")
    only_fail = st.checkbox("Only rows that really failed", value=False)
    pool = test[test["actual_failure"] == 1] if only_fail else test
    udi = st.selectbox("UDI (original row id)", pool["UDI"].tolist())
    row = test[test["UDI"] == udi].iloc[0]
    st.write(f"Actual failure: **{'yes' if row['actual_failure'] == 1 else 'no'}**")
    from src.features import ENGINEERED
    st.dataframe(pd.DataFrame([row[FEATURES + ENGINEERED]]), hide_index=True)
    st.caption("Last five columns are derived from the first five (TempDiff, Power, Strain, SpeedDT, WearSpeed); each model uses its own subset.")
    out_rows = []
    for k in MODELS:
        label, score, pred, task = MODELS[k]
        if k in avail:
            word = "predicted failure" if task == "classification" else "flagged unusual"
            out_rows.append({"Model": label, "Score": row[score], "Output": word if row[pred] == 1 else "no",
                             "Threshold": threshold_of(k)})
        else:
            out_rows.append({"Model": label, "Score": None, "Output": "not available", "Threshold": None})
    st.dataframe(pd.DataFrame(out_rows), hide_index=True)
    if shap_vals is not None and shap_meta.get("status") == "ok":
        r = shap_vals[shap_vals["UDI"] == udi].iloc[0]
        rf_inputs = [c[5:] for c in shap_vals.columns if c.startswith("shap_") and c != "shap_base_value"]
        contrib = pd.DataFrame({"feature": rf_inputs, "shap": [r[f"shap_{f}"] for f in rf_inputs]})
        st.plotly_chart(px.bar(contrib, x="shap", y="feature", orientation="h",
                               labels={"shap": "Effect on RF failure probability (probability units)"}
                               ).update_layout(height=300, title=f"Why the forest scored this row "
                               f"{row['rf_probability']:.3f} (base {r['shap_base_value']:.2f})"))
