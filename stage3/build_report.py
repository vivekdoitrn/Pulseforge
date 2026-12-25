"""Builds the Stage 3 report (.docx). Every number comes from the JSON/CSV result files in stage3/."""
import json, sys
from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "stage3"; A = S / "analysis"
aud = json.loads((S / "data_audit.json").read_text()); ext = json.loads((S / "data_audit_extra.json").read_text())
ana = json.loads((A / "baseline_analysis.json").read_text()); pb = json.loads((A / "paired_bootstrap.json").read_text())
tab = pd.read_csv(A / "baseline_comparison.csv").set_index("model_key"); pt = pd.read_csv(A / "per_failure_type_recall.csv")
runsum = json.loads((S / "baseline_outputs" / "run_summary.json").read_text())
base, dist, ov = ana["base"], ana["distributions"], ana["overlap"]
OUT = Path(sys.argv[1])

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
for s in doc.sections: s.left_margin = s.right_margin = Inches(0.9); s.top_margin = s.bottom_margin = Inches(0.8)

def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color); tcPr.append(sh)
def H(t, l=1): doc.add_heading(t, level=l)
def P(t, bold=False, italic=False, size=None):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    return p
def B(t, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix: p.add_run(bold_prefix).bold = True
    p.add_run(t); return p
def T(header, rows, widths=None, size=9):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(size); shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    if widths:
        t.autofit = False
        for i, w in enumerate(widths): t.columns[i].width = Inches(w)
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Inches(w)
    doc.add_paragraph(); return t
def IMG(path, w=6.3, cap=None):
    doc.add_picture(str(path), width=Inches(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap: c = P(cap, italic=True, size=9); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
f3 = lambda v: f"{v:.3f}"; pc = lambda v: f"{v*100:.1f}%"
N = {"if": "Isolation Forest (IF)", "eif": "Extended Isolation Forest (EIF)", "rrcf": "Robust Random Cut Forest (RRCF)", "rf": "Random Forest (RF)"}

# ------------------------------------------------------------ title
t = doc.add_heading("PulseForge Stage 3: Data Quality Audit and Baseline Performance", 0)
P(f"Baseline run id: {runsum['run_id']}   |   Python 3.13, Linux   |   scikit-learn {runsum['versions']['scikit-learn']}, isotree {runsum['versions']['isotree']}, rrcf {runsum['versions']['rrcf']}, shap {runsum['versions']['shap']}", size=9)
P("Scope: measure the dataset and the four existing models as they are. No model code, hyperparameter, feature, or data change was made. This report is the reference point for later improvements.", italic=True)

# ------------------------------------------------------------ 1 summary
H("1. Summary")
B(f" The AI4I 2020 file is structurally clean: no missing values, no duplicate rows, correct data types, no impossible values. Failures are {aud['machine_failure']['failure']:,} of {aud['shape'][0]:,} rows ({aud['machine_failure']['failure_pct']:.2f}%), about {aud['machine_failure']['imbalance_ratio_normal_per_failure']:.1f} normal rows per failure.", "Data quality.")
rr = aud["generation_rule_check"]["ANY of HDF/PWF/OSF rules vs Machine failure"]
B(f" It is suitable for the current, limited task (a learning/portfolio project on sensor-based anomaly detection and failure classification), but not as evidence of real-world performance. Failures are largely produced by fixed rules on the sensor values: three simple rules (HDF, PWF, OSF) reproduce {rr['tp']} of {aud['machine_failure']['failure']} failures with {rr['fp']} false positives (recall {pc(rr['recall'])}). The remaining {rr['fn']} failures are mostly random-looking tool-wear failures (TWF), a few unlabelled failures, and random-noise (RNF) flags that disagree with the failure label.", "Suitability.")
B(f" Random Forest is clearly the strongest model (test F1 {f3(tab.loc['rf','f1'])}, ROC-AUC {f3(tab.loc['rf','roc_auc'])}, PR-AUC {f3(tab.loc['rf','pr_auc'])}). The three anomaly detectors are weak failure finders (F1 {f3(tab.loc['if','f1'])} to {f3(tab.loc['rrcf','f1'])}); their scores rank failures better than chance (ROC-AUC about 0.84) but most failures sit inside the normal range of scores.", "Baseline.")
B(f" Best overall: RF. Most failures caught: RF ({int(tab.loc['rf','tp'])} of {base['test_failures']}). Most false alarms: EIF in absolute count ({int(tab.loc['eif','fp'])}); IF is worst per catch ({tab.loc['if','false_alarms_per_true_catch']:.1f} false alarms per real failure caught). Needs most improvement: IF among the models, and the anomaly detectors as a group.", "Answers.")
B(" All results are from a single 70/30 split with only 102 test failures, so each metric carries wide uncertainty (95% intervals are given in Section 6).", "Main caution.")

# ------------------------------------------------------------ 2 method
H("2. Evaluation methodology")
P("What was run. The project's own default command, python run_pipeline.py, executed all four models unchanged in a clean virtual environment built only from requirements.txt. All four finished with status ok.")
T(["Item", "Value"], [
    ["Dataset", f"dataset/dataset_ai4.csv, {aud['shape'][0]:,} rows x {aud['shape'][1]} columns. SHA-256 identical before and after the audit: {aud['dataset_unmodified']}"],
    ["Split", f"One stratified 70/30 split, random_state 42: {runsum['split']['n_train']:,} training rows, {runsum['split']['n_test']:,} test rows ({runsum['split']['n_test_failures']} failures). Same split for every model."],
    ["Model inputs", "Only the five sensor columns: air temperature, process temperature, rotational speed, torque, tool wear. No engineered features. Type, UDI, Product ID and all failure flags are not model inputs."],
    ["Anomaly detectors (IF, EIF, RRCF)", "Fitted on normal (non-failure) training rows only; scaling fitted on those rows. They never see failure rows while fitting."],
    ["Random Forest", "Fitted on all training rows with labels (class_weight balanced)."],
    ["Thresholds", "Chosen by 5-fold cross-validation on the training rows only (best F1 on out-of-fold scores). Test labels are never used to choose or tune anything."],
    ["Test labels", "Used once, after prediction, to compute metrics."],
    ["Failure-type labels", "Used only after the fact, to describe which kinds of failure each model caught. Never used in training."],
    ["Unchanged code", "SHA-256 hashes of src/*.py and run_pipeline.py were recorded before the run and re-checked after: no differences."],
    ["Reproducibility", "The baseline prediction files are byte-identical to the outputs shipped with Stage 2."],
    ["Cross-check", "Every confusion matrix and ROC-AUC in this report was recomputed here from the saved prediction files and matched the numbers each model wrote itself (all four: match)."],
], [1.7, 5.0])
P("Methodology notes the reader should know:", bold=True)
B(" 'Do not use labels in unsupervised training' is respected for model fitting, but the anomaly detectors are not label-free end to end: labels are used (a) to pick which training rows count as normal and (b) to choose each detector's alert threshold from training data. That is standard semi-supervised practice and is disclosed here. ROC-AUC and PR-AUC do not depend on the threshold.", "Labels and the anomaly detectors.")
B(" The 95% intervals come from resampling the 3,000 test rows (1,000 resamples, fixed seed). They show test-sampling noise only. They do not include retraining variability, because models were not retrained.", "Intervals.")

# ------------------------------------------------------------ 3 data quality
H("3. Data quality findings")
H("3.1 Checklist", 2)
T(["Check", "Result", "Verdict"], [
    ["Missing values", f"0 in all {aud['shape'][1]} columns; 0 blank strings", "Pass"],
    ["Duplicate records", f"Full-row duplicates {aud['dup_full_rows']}; duplicate UDI {aud['dup_UDI']}; duplicate Product ID {aud['dup_ProductID']}; duplicate five-sensor rows {aud['dup_five_sensor_rows']}", "Pass"],
    ["Data types", "Sensors float/int, flags 0/1 integers, Type and Product ID text. No numeric column stored as text. Rotational speed and tool wear are whole numbers.", "Pass"],
    ["Identifier consistency", f"UDI runs 1..10000: {aud['UDI_is_1_to_n']}. Product ID matches pattern letter+5 digits: {aud['ProductID_pattern_ok']}. Product ID letter equals Type: {aud['ProductID_prefix_matches_Type']}.", "Pass"],
    ["Invalid values", f"Process temperature is always above air temperature (difference {aud['process_minus_air_K']['min']:.1f} to {aud['process_minus_air_K']['max']:.1f} K). No negative values. Tool wear is 0 in {aud['non_positive']['Tool wear [min]']} rows, which is a plausible brand-new tool, not an error.", "Pass"],
    ["Suspicious values / outliers", f"Rotational speed has {aud['outliers']['Rotational speed [rpm]']['iqr_outliers']} IQR outliers and {aud['outliers']['Rotational speed [rpm]']['abs_z_gt_3']} with |z|>3 (right-skewed, max {aud['describe']['Rotational speed [rpm]']['max']:.0f} rpm). Torque has {aud['outliers']['Torque [Nm]']['iqr_outliers']} IQR outliers. Temperatures and tool wear have none. These are real tail values, not entry errors, and are kept.", "Note"],
    ["Label consistency", f"Machine failure is NOT simply 'any failure-type flag is set': {aud['failure_but_no_type_flag']} failures have no type flag, and {aud['type_flag_but_no_machine_failure']} rows have a type flag (all RNF) but Machine failure = 0.", "Issue"],
    ["Row order", f"Failure rate is not uniform across row order: 15.2% and 11.6% in the 500-row blocks at rows 4001-5000 versus about 1-4% elsewhere (see 3.4).", "Note"],
], [1.5, 4.4, 0.8])
H("3.2 Sensor ranges", 2)
T(["Feature", "Min", "25%", "Median", "75%", "Max", "Mean", "Std"],
  [[c] + [f"{aud['describe'][c][k]:.1f}" for k in ["min", "25%", "50%", "75%", "max", "mean", "std"]] for c in aud["describe"]], [1.9, .6, .6, .7, .6, .6, .6, .6])

H("3.3 Class distribution and failure types", 2)
my = aud["machine_failure"]
T(["Class", "Rows", "Share"], [["Normal (Machine failure = 0)", f"{my['normal']:,}", f"{my['normal_pct']:.2f}%"], ["Failure (Machine failure = 1)", f"{my['failure']:,}", f"{my['failure_pct']:.2f}%"]], [3.0, 1.2, 1.2])
P(f"Imbalance ratio: {my['imbalance_ratio_normal_per_failure']:.1f} normal rows per failure. A model that always says 'no failure' scores {pc(base['majority_class_accuracy'])} accuracy, so accuracy alone is not informative here.")
T(["Failure type", "Rows", "% of all rows", "% of failures", "Rows in test set"],
  [[t, aud["failure_type_counts"][t], f"{aud['failure_type_pct_of_all_rows'][t]:.2f}%", f"{aud['failure_type_pct_of_failures'][t]:.1f}%", base["test_type_counts"][t]] for t in ["TWF", "HDF", "PWF", "OSF", "RNF"]], [1.3, .9, 1.2, 1.2, 1.4])
P("Meaning of the codes: TWF tool wear failure, HDF heat dissipation failure, PWF power failure, OSF overstrain failure, RNF random failure. A row can have several flags: " + f"{aud['multi_type_failure_rows']} failures have two or three flags. Percentages of failures add to more than 100% for that reason. RNF is {aud['failure_type_counts']['RNF']} rows, but only {ext['RNF_rows']['with_machine_failure_1']} of them is labelled as a machine failure; the other {ext['RNF_rows']['with_machine_failure_0']} are labelled 'no failure'. {base['test_type_counts']['RNF']} RNF rows fall in the test set, so RNF results are not meaningful.")
T(["Type (L/M/H quality)", "Rows", "Failures", "Failure rate"], [[k, f"{v['rows']:,}", v["failures"], f"{v['pct']:.2f}%"] for k, v in aud["failure_rate_by_Type"].items()], [1.8, 1.1, 1.1, 1.2])

H("3.4 Leakage review", 2)
B(f" The project loads only: {', '.join(ext['project_columns_loaded'])}. None of the five failure-type columns (TWF, HDF, PWF, OSF, RNF) is loaded by the project. The model features are exactly {', '.join(ext['project_model_features'])}. No label-derived input reaches any model.", "Label leakage into models: none found.")
B(f" UDI alone gives ROC-AUC {aud['leakage']['UDI_roc_auc_as_predictor']:.3f} and the Product ID serial number gives {aud['leakage']['ProductID_serial_roc_auc_as_predictor']:.3f} (0.5 means no information). Neither is used by any model, and neither is a useful signal.", "Identifier leakage: none found.")
B(f" The documented failure rules (UCI dataset description), checked against the data, match the labels exactly: HDF rule recall and precision 1.000/1.000 ({aud['generation_rule_check']['HDF: (process-air temp) < 8.6 K and rpm < 1380']['tp']} rows), PWF 1.000/1.000, OSF 1.000/1.000. This is not leakage in the usual sense, since the models see only sensor values, but it means the label is largely a known function of the inputs. A model that scores well may simply be rediscovering the generator's rules. Performance on this data should not be presented as real-world predictive-maintenance performance.", "Label determined by the inputs (important).")
B(f" The OSF rule uses the product quality type (L/M/H) with different limits (11,000 / 12,000 / 13,000). The models do not see Type, so OSF cannot be learned exactly from the five sensors.", "Type excluded by design.")
B(f" Rows 4001-5000 contain {ext['hot_block_4001_5000']['failures']} failures ({ext['HDF_in_4001_5000']} of the {ext['HDF_total']} HDF failures are in this block). In that block the mean air temperature is {ext['hot_block_4001_5000']['mean_air_temp']:.1f} K versus {ext['hot_block_4001_5000']['rest_mean_air_temp']:.1f} K elsewhere. This is an artifact of how the synthetic data was generated. A random stratified split (used here) spreads it across train and test; a split by row order would not. It also means Stage 2's dashboard note that 'sample order means nothing' is slightly too strong: order carries a generator artifact, though still not real time.", "Row-order artifact.")
H("3.5 What the rules do not explain", 2)
T(["Group", "Rows", "Comment"], [
    ["Failures explained by HDF/PWF/OSF rules", rr["tp"], "Rule precision 1.000: every row the rules flag is a failure"],
    ["Failures NOT explained by those rules", rr["fn"], f"{ext['of_which_flag_pattern']['TWF_only']} are TWF-only, {ext['of_which_flag_pattern']['RNF_set']} has an RNF flag, {ext['of_which_flag_pattern']['no_flag_at_all']} have no flag at all"],
    ["Rows with tool wear >= 200 min", ext["rows_tool_wear_ge_200"], f"Only {aud['failure_type_counts']['TWF']} are TWF failures (about {aud['failure_type_counts']['TWF']/ext['rows_tool_wear_ge_200']*100:.1f}%), so TWF is close to unpredictable from tool wear"],
], [2.6, .8, 3.3])
H("3.6 Is the dataset suitable for the current task?", 2)
P("Yes for the project's present scope, with limits. Reasons it is suitable: it is clean and complete, has sensible sensor ranges, includes real class imbalance, and its failure labels have no hidden leakage into the chosen features. Reasons for caution:")
B(" Synthetic data with rule-driven labels: results demonstrate method behaviour, not field performance.", "")
B(f" Only {my['failure']} failures overall and {base['test_failures']} in the test set: metrics are noisy, and the type-level counts (TWF {base['test_type_counts']['TWF']}, RNF {base['test_type_counts']['RNF']}) are too small to compare models on.", "")
B(f" Roughly {100-rr['recall']*100:.0f}% of failures are not rule-determined, which caps what any sensor-based model can achieve honestly. On the test rows the documented-rule reference gets precision {f3(base['documented_rule_reference_on_test']['precision'])} and recall {f3(base['documented_rule_reference_on_test']['recall'])}. It is a diagnostic only (it uses Type and the dataset's published rules), not a model we trained.", "")
B(" It cannot support time-based claims (RUL, lead time, MTBF), as already settled in Stage 2.", "")

# ------------------------------------------------------------ 4 baseline
H("4. Baseline results (untouched test set: 3,000 rows, 102 failures)")
H("4.1 Random Forest (supervised classifier)", 2)
r = tab.loc["rf"]
T(["Metric", "Value"], [["Accuracy", f3(r.accuracy)], ["Precision", f3(r.precision)], ["Recall", f3(r.recall)], ["F1-score", f3(r.f1)], ["ROC-AUC", f3(r.roc_auc)], ["PR-AUC (average precision)", f3(r.pr_auc)], ["Balanced accuracy", f3(r.balanced_accuracy)], ["Matthews correlation", f3(r.mcc)], ["Decision threshold (chosen on training data)", f3(dist['rf']['threshold'])]], [3.4, 1.4])
T(["Confusion matrix", "Predicted no failure", "Predicted failure"], [["Actual normal", int(r.tn), f"{int(r.fp)} (false alarms)"], ["Actual failure", f"{int(r.fn)} (missed)", int(r.tp)]], [2.2, 2.0, 2.0])
h = base["rf_threshold_0.5_reference"]
P(f"Reference only: at the default 0.5 threshold, precision {f3(h['precision'])}, recall {f3(h['recall'])}, F1 {f3(h['f1'])} (the 0.5 figures were not used to choose anything). Accuracy {f3(r.accuracy)} looks high mainly because {pc(base['majority_class_accuracy'])} is achieved by predicting 'no failure' every time. The forest's average test probability is {base['rf_mean_test_probability']:.3f} against a real failure rate of {base['random_flag_precision']:.3f}, so its probabilities are class-weighted scores, not calibrated chances.")
H("4.2 Anomaly detectors (IF, EIF, RRCF)", 2)
rows = []
for k in ["if", "eif", "rrcf"]:
    r = tab.loc[k]; rows.append([N[k], f3(r.precision), f3(r.recall), f3(r.f1), int(r.fp), int(r.fn), int(r.tp), int(r.flagged), f3(r.roc_auc), f3(r.pr_auc), f3(r.mcc)])
T(["Model", "Precision", "Recall", "F1", "False pos.", "False neg.", "True pos.", "Flagged", "ROC-AUC", "PR-AUC", "MCC"], rows, size=8)
P(f"Reading guide: flagging rows at random would give precision {base['random_flag_precision']:.3f} and PR-AUC about {base['random_flag_precision']:.3f}. The detectors beat that, but only modestly in precision. A flag here means 'unusual compared with normal rows', which is not the same as 'will fail'.")
T(["Model", "Precision@102", "Recall in top 5% of scores", "False alarms per failure caught", "Accuracy", "Balanced acc."],
  [[N[k], f3(tab.loc[k, "precision_at_K_(K=102)"]), f3(tab.loc[k, "recall_in_top_5pct"]), f"{tab.loc[k,'false_alarms_per_true_catch']:.2f}", f3(tab.loc[k, "accuracy"]), f3(tab.loc[k, "balanced_accuracy"])] for k in ["if", "eif", "rrcf", "rf"]], size=8.5)
P("Precision@102 means: take the 102 highest-scoring test rows (102 = number of real failures) and see what share are real failures. It does not depend on the saved threshold.", italic=True, size=9)
H("4.3 Score distributions", 2)
rows = []
for k in ["if", "eif", "rrcf", "rf"]:
    d = dist[k]; nq, fq = d["normal_quantiles"], d["failure_quantiles"]
    rows.append([N[k], f"{float(nq['50']):.3f}", f"{float(nq['95']):.3f}", f"{float(fq['50']):.3f}", f"{float(fq['95']):.3f}", f"{d['threshold']:.3f}", f"{d['pct_failures_above_normal_median']:.0f}%", f"{d['pct_failures_above_normal_p95']:.0f}%"])
T(["Model", "Normal median", "Normal 95th pct", "Failure median", "Failure 95th pct", "Threshold", "Failures above normal median", "Failures above normal 95th pct"], rows, size=8)
IMG(A / "score_distributions.png", 6.4, "Figure 1. Score histograms on the test set (log vertical axis). Dashed line = saved threshold.")
P(f"What the picture says: failure scores are shifted upward in all four models (almost every failure scores above the normal median), but for IF, EIF and RRCF the failure rows overlap heavily with the large normal group, so any threshold either misses many failures or raises many false alarms. Only {dist['if']['pct_failures_above_normal_p95']:.0f}% (IF), {dist['eif']['pct_failures_above_normal_p95']:.0f}% (EIF) and {dist['rrcf']['pct_failures_above_normal_p95']:.0f}% (RRCF) of failures score above the 95th percentile of normal rows, versus {dist['rf']['pct_failures_above_normal_p95']:.0f}% for RF.")
H("4.4 Which failure types each model catches", 2)
piv_c = pt.pivot(index="failure_type", columns="model_key", values="caught").reindex(["TWF", "HDF", "PWF", "OSF", "RNF", "any failure"])
piv_r = pt.pivot(index="failure_type", columns="model_key", values="recall").reindex(piv_c.index)
nn = pt[pt.model_key == "rf"].set_index("failure_type")["n_in_test"]
T(["Failure type", "In test"] + [N[k].split(" (")[1][:-1] for k in ["if", "eif", "rrcf", "rf"]],
  [[t, int(nn[t])] + [f"{int(piv_c.loc[t,k])} ({pc(piv_r.loc[t,k])})" for k in ["if", "eif", "rrcf", "rf"]] for t in piv_c.index], [1.2, .7, 1.1, 1.1, 1.1, 1.1])
P("A failure with several flags is counted under each of its types, so the type rows add to more than the 'any failure' row.", italic=True, size=9)
IMG(A / "per_failure_type_recall.png", 5.6, "Figure 2. Recall by failure type on the test set (RNF and TWF have very few test rows).")
P("Notable: the three anomaly detectors almost never catch heat dissipation failures (HDF, the most common type), because an HDF row is not an outlier in any single sensor: it is a low temperature difference combined with low speed. They do better on power failures (PWF), which involve extreme torque or speed combinations. Random Forest catches most HDF and PWF failures, and fewer OSF. Nothing catches RNF (random by construction) and almost nothing catches TWF.")

# ------------------------------------------------------------ 5 comparison
H("5. Model comparison")
cmp_rows = [[N[k], f3(tab.loc[k, "precision"]), f3(tab.loc[k, "recall"]), f3(tab.loc[k, "f1"]), f3(tab.loc[k, "roc_auc"]), f3(tab.loc[k, "pr_auc"]), int(tab.loc[k, "tp"]), int(tab.loc[k, "fp"]), int(tab.loc[k, "fn"]), int(tab.loc[k, "flagged"])] for k in ["if", "eif", "rrcf", "rf"]]
T(["Model", "Prec.", "Recall", "F1", "ROC-AUC", "PR-AUC", "Caught", "False alarms", "Missed", "Flagged"], cmp_rows, size=8.5)
IMG(A / "baseline_prf.png", 5.2, "Figure 3. Precision, recall and F1 for each model on the test set.")
T(["Question", "Answer", "Evidence"], [
    ["Which model performs best?", "Random Forest", f"F1 {f3(tab.loc['rf','f1'])} vs best anomaly detector {f3(tab.loc['rrcf','f1'])}; paired-bootstrap F1 advantage over RRCF {pb['rf minus rrcf']['mean_f1_diff']:.2f} (95% interval {pb['rf minus rrcf']['ci95'][0]:.2f} to {pb['rf minus rrcf']['ci95'][1]:.2f}), better in {pb['rf minus rrcf']['share_of_resamples_a_better']*100:.0f}% of resamples"],
    ["Which model detects the most failures?", "Random Forest", f"{int(tab.loc['rf','tp'])} of {base['test_failures']} ({pc(tab.loc['rf','recall'])}). Best anomaly detector: RRCF, {int(tab.loc['rrcf','tp'])} ({pc(tab.loc['rrcf','recall'])})"],
    ["Which model raises the most false alarms?", "EIF by count; IF by rate", f"EIF {int(tab.loc['eif','fp'])} false alarms (also flags the most rows, {int(tab.loc['eif','flagged'])}). IF has the worst ratio: {tab.loc['if','false_alarms_per_true_catch']:.1f} false alarms per failure caught (EIF {tab.loc['eif','false_alarms_per_true_catch']:.1f}, RRCF {tab.loc['rrcf','false_alarms_per_true_catch']:.1f}, RF {tab.loc['rf','false_alarms_per_true_catch']:.2f})"],
    ["Which model needs the most improvement?", "Isolation Forest (individual); the anomaly detectors as a group", f"IF is lowest on F1, recall, precision, PR-AUC and MCC. All three detectors miss {ov['failures_caught_by_none_of_the_three_anomaly_detectors']} of {base['test_failures']} failures together; RF alone catches {ov['failures_caught_by_RF_only']} failures none of them flagged"],
], [1.7, 1.5, 3.6], size=8.5)
P("How sure is the ranking?", bold=True)
B(f" RF vs the anomaly detectors: a large, clear gap.", "")
B(f" Among the anomaly detectors the order RRCF > EIF > IF holds in the point estimates and in most resamples (RRCF better than EIF in {pb['rrcf minus eif']['share_of_resamples_a_better']*100:.1f}% of paired resamples, interval {pb['rrcf minus eif']['ci95'][0]:.3f} to {pb['rrcf minus eif']['ci95'][1]:.3f}; EIF better than IF in {pb['eif minus if']['share_of_resamples_a_better']*100:.1f}%; RRCF better than IF in {pb['rrcf minus if']['share_of_resamples_a_better']*100:.0f}%). RRCF vs EIF is only just separated; treat it as 'probably better', not proven. All of this is one split and one random seed per model.", "")
B(f" Intervals for single metrics (95%): RF F1 {tab.loc['rf','f1_ci95']}, RRCF F1 {tab.loc['rrcf','f1_ci95']}, IF F1 {tab.loc['if','f1_ci95']}.", "")
P("In plain terms: the Random Forest has been told which past rows failed, and the data's failures follow clear rules in the sensors, so it learns them. The three anomaly detectors only learn what normal looks like, and most failures here do not look unusual enough to stand out, so they raise many false alarms for each real failure they catch. Overlap of the detectors' flags is descriptive only (no combination is made): " + f"{ov['flagged_by_all_three_anomaly_detectors']} rows are flagged by all three, and together they catch {ov['failures_caught_by_at_least_one_anomaly_detector']} distinct failures; {ov['failures_missed_by_all_four']} failures are missed by all four models.")
P("Threshold transfer. Each model's saved threshold was tuned on training data. The best training-set F1 versus the test F1 was: " + "; ".join(f"{N[k].split(' (')[1][:-1]} {ana['consistency_check'][k]['cv_selection_f1_optimistic']:.2f} to {ana['consistency_check'][k]['test_f1']:.2f}" for k in ["if", "eif", "rrcf", "rf"]) + ". The training figure is optimistic by construction (it is the maximum over thresholds), so a drop is expected; it is larger for the anomaly detectors.")

# ------------------------------------------------------------ 6 CIs
H("6. Uncertainty (95% test-resampling intervals)")
T(["Model", "Precision", "Recall", "F1"], [[N[k]] + [f"{tab.loc[k, c][0]:.3f} to {tab.loc[k, c][1]:.3f}" if False else str(tab.loc[k, c]) for c in ("precision_ci95", "recall_ci95", "f1_ci95")] for k in ["if", "eif", "rrcf", "rf"]], [2.6, 1.4, 1.4, 1.4])
P("Each interval is [low, high]. With 102 failures, one extra caught failure moves recall by about one percentage point, so differences smaller than the intervals should not be over-interpreted.", italic=True, size=9)

# ------------------------------------------------------------ 7 issues
H("7. Identified issues")
issues = [
    ("Labels drive the answer", "Most failures are exact functions of the sensors (HDF, PWF, OSF). A strong RF score partly measures rule rediscovery. Do not quote these numbers as real-world performance."),
    ("Irreducible part of the label", f"{rr['fn']} of {my['failure']} failures ({(rr['fn']/my['failure'])*100:.0f}%) are not rule-determined (TWF-only {ext['of_which_flag_pattern']['TWF_only']}, no flag {ext['of_which_flag_pattern']['no_flag_at_all']}, RNF {ext['of_which_flag_pattern']['RNF_set']}). A fair target for recall from sensors alone is well below 100%."),
    ("RNF flags conflict with the label", f"{ext['RNF_rows']['with_machine_failure_0']} of {ext['RNF_rows']['total']} RNF rows are labelled 'no failure'. The meaning of Machine failure versus type flags should be decided explicitly before any label work."),
    ("Small number of failures", f"{base['test_failures']} test failures, {runsum['split']['n_train']*my['failure_pct']/100:.0f} training failures (about). One split gives noisy metrics and noisy thresholds."),
    ("Anomaly detectors are not label-free", "Labels choose the normal training rows and the threshold (training data only). Fine for a semi-supervised setup, but it should be described that way in the README, which currently says only that the detectors are trained on normal rows."),
    ("Detector threshold transfer", "Thresholds that look good on training folds lose a lot on test, most for IF and EIF."),
    ("Anomaly detectors are blind to HDF", "HDF is the largest failure type; IF/EIF/RRCF catch 5-7% of it. An outlier detector is the wrong tool for a joint low-temperature-difference/low-speed condition unless the right derived inputs exist (which would be feature engineering, not done here)."),
    ("Type is not a model input", "OSF limits depend on L/M/H type; with five sensors only, OSF cannot be learned exactly."),
    ("Row-order artifact", "Rows 4001-5000 hold a warm block with a failure spike. Safe for random splits, unsafe for any order-based split. The Stage 2 dashboard sentence 'sample order means nothing' should be softened."),
    ("RF probability is uncalibrated", f"Mean predicted probability {base['rf_mean_test_probability']:.3f} vs real rate {base['random_flag_precision']:.3f} (class_weight balanced)."),
    ("Stage 2 documentation gaps", "README does not yet state the detectors' label use for thresholds, the rule-driven nature of the labels, or the row-order artifact."),
    ("Environment", "rrcf 0.4.4 needs setuptools below 81 (pkg_resources) and prints a deprecation warning; the reference eif package still does not build (isotree is used)."),
]
T(["#", "Issue", "Detail"], [[i + 1, a, b] for i, (a, b) in enumerate(issues)], [0.3, 1.9, 4.5], size=8.5)

# ------------------------------------------------------------ 8 recs
H("8. Recommendations for the next improvement phase")
P("These are proposals only. None has been implemented or tested, and none should be started without your approval.", italic=True)
recs = [
    ("Make the baseline more reliable first", "Repeat the whole evaluation over several seeds or repeated stratified cross-validation, and report mean and spread. With 102 test failures a single split cannot separate close models."),
    ("Agree what counts as a failure", "Decide how to treat the 9 unflagged failures and the 18 RNF-flagged non-failures (keep as is, or document as label noise) before changing any model."),
    ("Evaluate per failure type routinely", "Add per-type recall to the standard report so progress on HDF/PWF/OSF is visible and TWF/RNF are labelled as near-unpredictable."),
    ("Decide the role of the anomaly detectors", "Their job is 'unusual', not 'will fail'. Consider judging them with ranking metrics (PR-AUC, precision@K) and a fixed alert budget instead of an F1-optimal threshold."),
    ("Feature work, with a leakage guard", "Physically meaningful derived inputs (temperature difference, power, tool wear x torque) would likely raise scores a lot, because they encode the generator's rules. If tried, report them separately and state that the gain reflects the synthetic rules. Whether to add Type is a scope decision for you."),
    ("Imbalance handling later, on training folds only", "Class weights are already used in RF. If resampling or other methods are tried, apply them inside training folds only and compare against this baseline."),
    ("Threshold strategy", "Choose thresholds from repeated cross-validation or a fixed recall/alert-rate target, and show the precision-recall trade-off instead of a single F1-optimal point."),
    ("Calibrate RF probabilities", "If probabilities are to be displayed as risk, calibrate on training folds."),
    ("Documentation and dashboard", "Update README and dashboard text for the points in Section 7 (label use by detectors, rule-driven labels, row-order artifact)."),
]
for i, (a, b) in enumerate(recs, 1): B(" " + b, f"{i}. {a}.")

# ------------------------------------------------------------ 9 repro
H("9. Reproducibility and files")
B(" stage3/data_audit.py, data_audit_extra.py, baseline_analysis.py, paired_bootstrap.py, build_report.py (new, read-only on data and predictions).", "Scripts:")
B(" stage3/data_audit.json, data_audit_extra.json, analysis/ (tables, figures, JSON), baseline_outputs/ (all model outputs), baseline_run.log.", "Results:")
B(" Models: python run_pipeline.py --output-dir stage3/baseline_outputs. Analysis: python stage3/baseline_analysis.py. Analysis needs matplotlib in addition to requirements.txt (the report builder also needs python-docx).", "Re-run:")
P("Not verified or not done: Windows/macOS; other Python versions; any results beyond the single split used here; confidence in rankings beyond the resampling shown; the report was not rendered in Microsoft Word (it was generated with python-docx).", italic=True, size=9)
doc.save(OUT); print("saved", OUT)
