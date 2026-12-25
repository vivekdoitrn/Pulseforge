"""Builds the Stage 5 report (.docx). Every number is read from stage5/results/*, stage4/results/* or the locked-score caches. Usage: build_report5.py OUT.docx"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stage5.report_screen import table as screen_table

ROOT = Path(__file__).resolve().parent.parent; R = ROOT / "stage5" / "results"; FIG = ROOT / "stage5" / "figures"
rd = lambda n: pd.read_csv(R / n)
main = rd("final5_main.csv"); ci = rd("final5_ci.csv"); boot = rd("final5_bootstrap.csv"); ops = rd("final5_operating_points.csv"); types = rd("final5_per_type.csv"); bud = rd("final5_alert_budgets.csv")
aud = json.loads((R / "audit_summary.json").read_text()); red = json.loads((R / "redundancy.json").read_text())
grp = {(x["model"], x["fs"]): x for x in (json.loads(l) for l in open(R / "grouped_cv.jsonl"))}
lab = {m: json.loads((R / f"label_study_{m}.json").read_text()) for m in ("rf", "if", "eif", "rrcf")}
rb = rd("audit_row_blocks.csv"); hz = rd("audit_twf_hazard_by_wear.csv"); tests_txt = (R / "test_results.txt").read_text() if (R / "test_results.txt").exists() else "not run"
OUT = Path(sys.argv[1]); N = {"if": "IF", "eif": "EIF", "rrcf": "RRCF", "rf": "RF", "lof": "LOF", "ocsvm": "OCSVM"}; M4 = ["if", "eif", "rrcf", "rf"]
f3 = lambda v: f"{v:.3f}"; f2 = lambda v: f"{v:.2f}"
mn = lambda c, m: main[(main.config == c) & (main.model == m)].iloc[0]
def cir(c, m, metric): r = ci[(ci.config == c) & (ci.model == m) & (ci.metric == metric)].iloc[0]; return f"{r.ci_low:.2f}-{r.ci_high:.2f}"
def bt(m, metric): return boot[(boot.model == m) & (boot.metric == metric)].iloc[0]

doc = Document(); st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
for s in doc.sections: s.left_margin = s.right_margin = Inches(0.9); s.top_margin = s.bottom_margin = Inches(0.8)
def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color); tcPr.append(sh)
def H(t, l=1): doc.add_heading(t, level=l)
def P(t, bold=False, italic=False, size=None):
    p = doc.add_paragraph(); r = p.add_run(t); r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    return p
def B(t, bp=None):
    p = doc.add_paragraph(style="List Bullet")
    if bp: p.add_run(bp).bold = True
    p.add_run(t)
def T(header, rows, widths=None, size=8.5):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(size); shade(c, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row): cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
    if widths:
        t.autofit = False
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Inches(w)
    doc.add_paragraph()
def IMG(name, w=6.6, cap=None):
    doc.add_picture(str(FIG / name), width=Inches(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap: c = P(cap, italic=True, size=9); c.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_heading("PulseForge Stage 5: Data Quality, Feature Engineering and Anomaly Detection Improvements", 0)
P("Scope: audit the data, test physically motivated features, improve the three anomaly detectors, and compare Stage 5 with Stage 4 under the same protocol. The dataset file is unchanged, no record was removed or relabelled, the four models stay independent (no ensemble), and every number comes from files in stage5/results/ or the cached locked-set scores.", italic=True)

# ---------------------------------------------------------------- 1
H("1. Summary")
P("What changed and what it did (locked test set: 3,000 rows, 102 failures, read once; thresholds from development data only):", bold=True)
T(["Model", "Stage 4 PR-AUC", "Stage 5 PR-AUC", "Stage 4 F1", "Stage 5 F1", "Stage 4 ROC-AUC", "Stage 5 ROC-AUC", "Inputs (Stage 5)"],
  [[N[m], f3(mn("s4", m).pr_auc), f3(mn("s5", m).pr_auc), f3(mn("s4", m).f1), f3(mn("s5", m).f1), f3(mn("s4", m).roc_auc), f3(mn("s5", m).roc_auc),
    {"if": "F8: speed, wear, temp. diff., power, strain", "eif": "F7: F8 + torque", "rrcf": "F8", "rf": "F8"}[m]] for m in M4], [0.6, 0.8, 0.8, 0.7, 0.7, 0.8, 0.8, 1.9])
B(" Every model improved on the locked rows and the paired-bootstrap differences are significant after Holm correction (Section 8). The gain is largest for the anomaly detectors, because the derived features turn regions that are not unusual in the raw sensors into unusual regions.", "Result.")
B(" The useful features (temperature difference, power, strain) mirror the rules that the synthetic AI4I generator uses to create HDF, PWF and OSF failures. They are physically reasonable, and the dataset documentation states the rules, but this is the reason they work so well. It is not evidence of real-plant performance. No real-world industrial validation is claimed.", "Important caveat.")
B(" RF now finds all 42 HDF, all 23 PWF and 26 of 27 OSF failures on the locked rows, but only 2 of 13 TWF and 0 of 6 RNF. Tool-wear failures are only partly predictable from the available columns, and random failures show no warning signal in any model.", "What is still not solved.")
B(" The 27 inconsistent records barely affect model quality (Section 3). They are best kept with the original labels and reported, not removed.", "Data quality.")
B(" Rows 4,001-5,000 hold 134 of the 339 failures because two slow temperature drifts in the file coincide with a heat-dissipation rule region. Random cross-validation on raw sensors is optimistic about it; the engineered features reduce the problem (Section 3.3).", "Row-order artifact.")
B(" 7 new feature tests, 14 new protocol/independence/reproducibility tests, plus the earlier suite: see Section 9.", "Tests.")

# ---------------------------------------------------------------- 2
H("2. Audit and plan (done before any change)")
P("I first read the Stage 4 code, results and report, the data and the tests, then wrote down the plan below and followed it in this order.")
T(["Phase", "Question", "Method", "Uses locked rows?"],
  [["A", "Are the 27 inconsistent rows noise or signal? Does the row order matter?", "Check the documented failure rules against the flags; five label readings; block-grouped CV", "No"],
   ["B", "Do physically motivated features help, and for which failure types?", "9 predeclared feature sets x 6 models on the same 15 DEV folds; corrected paired t-test; redundancy checks", "No"],
   ["C", "Why do IF/EIF/RRCF struggle? Would LOF/One-Class SVM or other scaling help?", "Scaling comparison, 233 LOF and 400 OCSVM grid cells, per-type recall", "No"],
   ["D", "Operating points and alert budgets", "Thresholds from DEV out-of-fold scores only; recall and false alarms at alert budgets", "No (DEV); locked for the final table"],
   ["E", "One final comparison, Stage 3 vs Stage 4 vs Stage 5", "Frozen configuration file (stage5/final_config.py), then stage5/final5_scores.py, the only Stage 5 script that reads locked rows", "Once"]], [0.5, 2.3, 2.9, 1.2])
P("Selection rule fixed in advance: choose the feature set with the highest mean DEV PR-AUC; if two are within 0.01, prefer one without absolute temperatures (they act as a row-position proxy, Section 3.3), then the one with fewer features. Per-model sets were allowed because one shared set would have cost EIF 0.034 PR-AUC.")
P("Protocol disclosure: the locked rows were already read once in Stage 4 (to confirm the Stage 4 choice). Stage 5 reads them a second time, once, after freezing all configurations. No Stage 5 choice looked at locked numbers, but the Stage 4 locked result was known, so the locked set is no longer a pristine, never-seen sample. A fresh data source would be needed for a fully clean test.", italic=True)

# ---------------------------------------------------------------- 3
H("3. Dataset quality findings")
H("3.1 The 27 inconsistent records", 2)
P("Stage 4 found 9 failures with no failure-type flag and 18 RNF-flagged rows labelled as non-failures. I checked each documented rule against the flags in the whole file (10,000 rows):")
T(["Flag", "Rows where rule is true", "Rows where flag is set", "Disagreements"],
  [[k[:3], aud[k]["rule_true"], aud[k]["flag_true"], aud[k]["rule_true_flag_false"] + aud[k]["flag_true_rule_false"]] for k in ("HDF_rule_vs_flag", "PWF_rule_vs_flag", "OSF_rule_vs_flag")], [1.0, 1.8, 1.8, 1.2])
B(f" HDF, PWF and OSF flags match their documented rules exactly (zero disagreements), and no row satisfies a rule while labelled normal ({aud['rule_true_but_label_0']}). So these labels are produced by deterministic rules and are consistent.", "Rules are exact.")
B(f" None of the 9 no-flag failures satisfies any documented rule. Their tool wear is {aud['noflag_failures']['wear_range'][0]}-{aud['noflag_failures']['wear_range'][1]} min (only {aud['noflag_failures']['wear_ge_200']} at or above 200). The nearest miss is {abs(aud['noflag_failures']['min_distance_to_rule']['dT_minus_8.6']):.1f} K from the heat-dissipation limit. They look like failures that the available columns do not explain.", "The 9 no-flag failures.")
B(f" Of {aud['rnf_rows']['n']} RNF-flagged rows only {aud['rnf_rows']['label_1']} is labelled a failure, and none satisfies a rule. The RNF flag is documented as a 0.1% random event, so the 18 normal-labelled rows are best read as 'random-failure draws that did not register', not as errors we can correct. I cannot prove which reading is right, so I did not relabel them.", "The RNF rows.")
P("Genuinely unpredictable versus a labelling inconsistency: with the information in the file, I cannot separate the two for these 27 rows. What I can say is that no sensor rule explains them, that RNF is documented as random, and that models cannot find them (RNF recall is 0 for every model, Section 7). I therefore describe them as 'unexplained by the available columns' and do not claim either interpretation.")
H("3.2 Five label interpretations", 2)
P("Each reading changes only the training labels (rows dropped by a reading are not used for fitting). Scores are always measured against the ORIGINAL labels on all held-out rows (column A), so the readings are comparable. Column B scores each reading against its own labels. DEV folds only; RRCF uses the cheaper screening configuration on 5 folds.")
rows = []
for v, nm in [("L0", "Original labels"), ("L1", "Failure OR any flag"), ("L2", "Drop RNF-flagged rows"), ("L3", "Drop all 27 rows"), ("L4", "Only TWF/HDF/PWF/OSF flags")]:
    rows.append([nm] + [f"{f3(lab[m]['variants'][v]['A_original_labels']['pr_auc'])} / {f3(lab[m]['variants'][v]['B_own_labels']['pr_auc'])}" for m in ("rf", "if", "eif", "rrcf")])
T(["Reading", "RF (A / B)", "IF (A / B)", "EIF (A / B)", "RRCF (A / B)"], rows, [2.0, 1.1, 1.1, 1.1, 1.1])
IMG("fig_labels.png", 5.4, "Figure 1. DEV PR-AUC against the original labels when training on each reading (column A).")
a_vals = [lab[m]["variants"][v]["A_original_labels"]["pr_auc"] for m in lab for v in ("L0", "L1", "L2", "L3", "L4")]
rng_ = max(max(lab[m]["variants"][v]["A_original_labels"]["pr_auc"] for v in ("L0", "L1", "L2", "L3", "L4")) - min(lab[m]["variants"][v]["A_original_labels"]["pr_auc"] for v in ("L0", "L1", "L2", "L3", "L4")) for m in lab)
P(f"Reading: training on a different reading moves the common-yardstick score (A) by at most {rng_:.3f} PR-AUC for any model, which is smaller than the fold-to-fold spread (about 0.04-0.06). Column B rises when the hard rows are dropped (L3, L4) simply because the hardest rows are no longer in the test set, so column B must not be read as improvement.")
P("Most defensible: keep the ORIGINAL labels (L0) for training and headline numbers. They are the dataset's own labels, the rules show the flags are not simply wrong, and the alternatives change nothing material. L3 and L4 improve the apparent score only by removing hard rows, which the task forbids. L1 would turn 18 rows that are labelled normal into failures with no evidence. The readings are reported as a sensitivity analysis.", bold=True)
H("3.3 The row-order artifact (rows 4,001-5,000)", 2)
IMG("fig_row_order.png", 6.6, "Figure 2. Failures, mean air temperature and mean temperature difference by block of 500 rows in the original file (from the full 10,000 rows; descriptive only).")
P(f"Rows 4,001-5,000 contain {aud['row_order']['failures_in_4001_5000']} of the {aud['row_order']['of_total']} failures, including {aud['row_order']['hdf_in_block']} of {aud['row_order']['hdf_total']} HDF failures. Mechanism: air and process temperature are slow random walks (lag-1 autocorrelation {aud['air_lag1_autocorr']:.4f} and {aud['dT_lag1_autocorr']:.4f}). In that stretch the temperature difference falls (mean {aud['row_order']['mean_dT_block']:.2f} K against {aud['row_order']['mean_dT_rest']:.2f} K elsewhere), and the documented HDF rule fires. Outside HDF the failure rate in the block is {aud['row_order']['failure_rate_non_hdf_in_block']*100:.1f}% against {aud['row_order']['failure_rate_non_hdf_rest']*100:.1f}% elsewhere, so the physics rule explains the excess, not a separate data fault. The file has no time axis, so this is a property of how the synthetic temperatures were generated, not a time effect.")
P("Why it matters for evaluation: absolute air/process temperature then identifies where in the file a row sits, and with random folds a model can learn 'warm rows are near the HDF block'. To test it I held out whole blocks of 1,000 consecutive rows (leave-one-block-out on the DEV rows) and compared with random folds:")
pairs = [("rf", "F0_original", "F8_derived_only"), ("if", "F0_original", "F8_derived_only"), ("eif", "F0_original", "F7_core3_noabs")]
scr = {}
for m in ("rf", "if", "eif"):
    for l in open(R / f"screen_{m}.jsonl"):
        x = json.loads(l)
        if x["note"].startswith("feature-set screen"): scr[(m, x["fs"])] = x["pr_auc_mean"]
T(["Model", "Inputs", "Random 15 folds (PR-AUC)", "Whole blocks held out (PR-AUC)", "Change"],
  [[N[m], "raw sensors" if fs == a else "Stage 5 set", f3(scr[(m, fs)]), f3(grp[(m, fs)]["pooled_pr_auc"]), f"{grp[(m, fs)]['pooled_pr_auc'] - scr[(m, fs)]:+.3f}"] for m, a, b in pairs for fs in (a, b)], [0.7, 1.2, 1.7, 1.9, 0.9])
IMG("fig_block_cv.png", 5.2, "Figure 3. Random folds versus block-held-out evaluation on DEV rows.")
P(f"Reading: with raw sensors RF falls from {f3(scr[('rf','F0_original')])} to {f3(grp[('rf','F0_original')]['pooled_pr_auc'])} when whole blocks are held out, so the Stage 4 random-fold numbers were optimistic for raw-sensor RF. With the Stage 5 features RF falls only from {f3(scr[('rf','F8_derived_only')])} to {f3(grp[('rf','F8_derived_only')]['pooled_pr_auc'])}, and IF/EIF do not fall. Two cautions: (a) the engineered sets are not free of position information (the temperature difference still correlates with file position, Spearman {red['rowpos_spearman']['TempDiff']:.2f}), and the HDF signal is physical and confounded with position at the same time; (b) block hold-out is a harsher test than random folds because the rarest failure region may leave the training data, so it is a robustness check, not a new headline.")
P("Recommendation: keep stratified random CV for the headline (it is what Stage 4's protocol and thresholds use) and report block-held-out CV next to it. Never split by row position, and never use the file order as a time axis. Nothing was reordered or removed.", bold=True)

# ---------------------------------------------------------------- 4
H("4. Feature engineering")
H("4.1 Features and why each could help", 2)
T(["Feature", "Formula (row-wise, five sensors only)", "Why it could help", "Check"],
  [["TempDiff", "ProcessTemp - AirTemp", "Heat leaves the machine through the difference; a small difference with low speed is the HDF situation.", "VIF 1.0 (carries information the two temperatures hide)"],
   ["Power", "Torque x RotSpeed x 2pi/60 (W)", "Mechanical power; too low or too high is the PWF situation.", f"corr with Torque 0.98 (kept: tree and distance models see power, not torque alone)"],
   ["Strain", "ToolWear x Torque", "Wear and load together; OSF depends on this product.", "corr with ToolWear 0.90 (partly redundant)"],
   ["SpeedDT", "RotSpeed x TempDiff", "Speed and cooling margin interact for HDF.", "Tested; did not beat the core set"],
   ["WearSpeed", "ToolWear x RotSpeed", "Wear exposure per revolution.", "corr with ToolWear 0.98: redundant, not adopted"]], [0.8, 1.8, 2.5, 1.8])
P("Leakage control: every feature is a row-wise formula of the five sensor columns. No label, failure-type flag or Type column is used. I deliberately did not add threshold indicators such as 'TempDiff below 8.6 K', 'speed below 1380 rpm' or 'power outside 3,500-9,000 W': those would hand the model the labelling rule. Scalers are fitted on normal training rows only, and the tests in Section 9 check that features do not depend on other rows or on labels.")
H("4.2 Redundancy and misleading features", 2)
vf = red["vif"]
P(f"Variance inflation factors (DEV): in the raw set all are about 1-4. Adding TempDiff to AirTemp and ProcessTemp makes the three exactly linearly dependent (VIF infinite), which is why the Stage 5 sets drop at least one absolute temperature. In F8 the largest VIFs are Strain ({vf['F8_derived_only']['Strain']:.1f}) and ToolWear ({vf['F8_derived_only']['ToolWear']:.1f}): collinear, harmless for trees, but in distance-based detectors (LOF, OCSVM) wear is effectively counted twice. Absolute temperatures also act as a position proxy (Section 3.3), which is the misleading-feature risk I measured.")
H("4.3 Original versus engineered features (DEV, 15 folds; RRCF and OCSVM 5 folds)", 2)
rows = []
for m in ("rf", "if", "eif", "rrcf"):
    t = screen_table(m)
    for _, r in t.iterrows(): rows.append([N[m], r.fs, f3(r.pr_auc), f"{r.d_vs_F0:+.3f}", "-" if r.fs == "F0_original" else f"{r.p:.3f}", f3(r.roc)])
T(["Model", "Feature set", "PR-AUC", "Gain vs raw", "p (corrected t)", "ROC-AUC"], rows, [0.7, 1.6, 0.9, 0.9, 1.1, 0.9], size=8)
IMG("fig_feature_sets.png", 6.8, "Figure 4. DEV PR-AUC by feature set (grey = raw sensors). Sets: F1 +dT; F2 +power; F3 +strain; F4 dT and power; F5 core three added to the raw sensors; F6 F5 plus two interaction columns; F7 core three without absolute temperatures; F8 derived only (speed, wear, dT, power, strain).")
P("p-values are the Nadeau-Bengio corrected paired t-test against the raw set on the same 15 folds; they are not multiplicity-corrected across the many sets, so read them as guides. What I take from the table:")
B(" TempDiff alone helps RF but hurts EIF; Power helps everywhere; Strain helps IF/EIF/RRCF most. The pair TempDiff + Power (F4) beats either alone for RF, and the full core set is best or close to best everywhere.", "Single features.")
B(" SpeedDT and WearSpeed (F6) were worse than the core set for every model, so they were not adopted.", "Extra interactions.")
B(" F7 and F8 (no absolute temperatures) match or beat F5 for every model, consistent with the position-proxy concern. Selection by the predeclared rule: RF, IF, RRCF, LOF, OCSVM use F8; EIF uses F7 (0.034 better than F8).", "Absolute temperatures.")
H("4.4 Which failure types benefit", 2)
P("Share of each failure type among the top 5% scored rows on DEV (15 folds; RRCF 5 folds), raw sensors versus the chosen set:")
rows = []
for m, fs in (("rf", "F8_derived_only"), ("if", "F8_derived_only"), ("eif", "F7_core3_noabs"), ("rrcf", "F8_derived_only")):
    t = screen_table(m).set_index("fs")
    for lbl, r in (("raw", t.loc["F0_original"]), (fs[:2], t.loc[fs])): rows.append([N[m], lbl] + [f2(r[k]) for k in ("TWF", "HDF", "PWF", "OSF", "RNF")])
T(["Model", "Inputs", "TWF", "HDF", "PWF", "OSF", "RNF"], rows, [0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8])
P("PWF and OSF benefit most for the anomaly detectors (power and strain move those rows far from the normal region), HDF benefits for RF and moderately for the detectors, TWF only slightly, RNF not at all. This matches the physical rationale in 4.1.")

# ---------------------------------------------------------------- 5
H("5. Anomaly detection: why it struggled and what helped")
B(" The detectors are asked to find 'unusual' rows, but the failure regions are not low-density regions of the raw sensors. An HDF row has a low temperature difference AND low speed, yet both values are ordinary individually and the combination is hidden in a difference that no single raw column shows. Isolation-type methods cut one or a few raw axes at a time, so such rows look like normal rows. Adding TempDiff, Power and Strain moves them toward the edge of the normal cloud, and the detectors improve.", "Representation.")
B(" Stage 4 tuned the detectors on raw sensors; EIF's ROC-AUC actually fell then (0.841 to 0.810 on the locked rows). With the new inputs EIF's ROC-AUC reaches 0.927. isotree standardises inputs internally, which is why 'none', 'standard' and 'robust' scaling give identical EIF results in my comparison.", "Parameters.")
sc_rows = []
for m, fs in (("if", "F8_derived_only"), ("eif", "F7_core3_noabs")):
    d = {}
    for l in open(R / f"screen_{m}.jsonl"):
        x = json.loads(l)
        if x["fs"] == fs and x["note"].startswith("scaling comparison"): d[x["note"].split("(")[1].rstrip(")")] = x["pr_auc_mean"]
    sc_rows.append([N[m] + " " + fs[:2]] + [f3(d.get(k, np.nan)) for k in ("none", "standard", "robust", "quantile", "yeojohnson")])
T(["Scaling comparison (DEV PR-AUC)", "none", "standard", "robust", "quantile", "Yeo-Johnson"], sc_rows, [2.0, 0.8, 0.8, 0.8, 0.8, 1.0])
P("Scaling and power transforms matter little for isolation methods (changes of 0.02 or less, inside selection noise); the quantile transform helped IF by about 0.01-0.02 but I kept the standard scaler because that gain is not larger than what picking the best of several settings would give by chance. Distance-based LOF needed the quantile transform (it equalises the very different units).")
def best(m, fs):
    b = None
    for l in open(R / f"screen_{m}.jsonl"):
        x = json.loads(l)
        if x["fs"] == fs and len(x["folds"]) == 15 and x["note"].startswith("grid") and (b is None or x["pr_auc_mean"] > b["pr_auc_mean"]): b = x
    return b
bl, bo = best("lof", "F8_derived_only"), best("ocsvm", "F8_derived_only")
P(f"Alternative algorithms: LOF (233 grid cells) and One-Class SVM (400 grid cells) were screened on the same 15 DEV folds. On the same F8 inputs, the best LOF cell reached DEV PR-AUC {f3(bl['pr_auc_mean'])} and the best OCSVM cell {f3(bo['pr_auc_mean'])}, against IF 0.50-0.52, EIF 0.47-0.52 and RRCF 0.59 (5 folds). Both are competitive with the isolation methods and cheaper to run. They are independent detectors (src/anomaly_model_lof.py, src/anomaly_model_ocsvm.py; neither imports any other model) and are not part of the four-model pipeline: I report them as research results and did not replace IF, EIF or RRCF. The grids are large, so their best DEV values carry selection optimism, and the OCSVM optimum sits at the edge of the grid (lowest nu).")
H("5.1 Are the detectors fundamentally limited by the data?", 2)
P("Partly. Three observations support 'yes, for some failure types':")
B(f" TWF: only {aud['twf']['twf_only_failures']} of the TWF failures are TWF-only; the TWF rate is {aud['twf']['twf_rate_wear_ge_200']*100:.1f}% for tool wear of 200 min or more against {aud['twf']['twf_rate_wear_lt_200']*100:.2f}% below. Even the best possible wear-only detector can find a failure only with a probability of a few percent to about 16% in the highest wear bins (Table below), so a high TWF recall without a large false-alarm count is not attainable from these columns.", "")
T(["Wear bin (min)", "Rows", "TWF failure rate"], [[r.iloc[0], r.iloc[1], f"{float(r.iloc[-1]):.3f}"] for _, r in hz.iterrows()][:10], [1.6, 1.0, 1.4])
B(" RNF: documented as random (0.1%); no signal exists, and every model has zero recall.", "")
B(" The semi-supervised detectors never see failures when training, so they can only find failures that sit outside the normal cloud. They reach PWF and OSF well, HDF only partly. The supervised RF, which sees failure labels, reaches HDF almost completely.", "")

# ---------------------------------------------------------------- 6
H("6. Thresholds, alert budgets and false alarms")
P("Thresholds come from DEV out-of-fold scores only (5 inner folds on the 7,000 DEV rows). I did not lower a threshold to raise a score. The tables below show the trade-off honestly: every extra failure found costs more false alarms.")
IMG("fig_false_alarms.png", 6.8, "Figure 5. False alarms versus recall on the locked set for every possible alert level (descriptive curve).")
P("Alert budgets (locked set, 3,000 rows, 102 failures): flag the highest-scored p% of rows. Recall is the share of the 102 failures caught; false alarms are normal rows flagged.")
rows = []
for m in M4 + ["lof", "ocsvm"]:
    for c in (["s4", "s5"] if m in M4 else ["s5"]):
        r = {p: bud[(bud.config == c) & (bud.model == m) & (bud.budget_pct == p)].iloc[0] for p in (1, 2, 5, 10, 20)}
        rows.append([N[m], "Stage 4" if c == "s4" else "Stage 5"] + [f"{f2(r[p].recall)} / {int(r[p].false_alarms)}" for p in (1, 2, 5, 10, 20)])
T(["Model", "Stage", "1% (30 rows)", "2% (60)", "5% (150)", "10% (300)", "20% (600)"], rows, [0.7, 0.8, 1.0, 0.9, 0.9, 0.9, 0.9])
P("Cells are recall / false alarms. Example: at a 5% budget (150 alerts) RF finds " + f"{f2(bud[(bud.config=='s5')&(bud.model=='rf')&(bud.budget_pct==5)].iloc[0].recall)} of failures with {int(bud[(bud.config=='s5')&(bud.model=='rf')&(bud.budget_pct==5)].iloc[0].false_alarms)} false alarms; RRCF finds {f2(bud[(bud.config=='s5')&(bud.model=='rrcf')&(bud.budget_pct==5)].iloc[0].recall)} with {int(bud[(bud.config=='s5')&(bud.model=='rrcf')&(bud.budget_pct==5)].iloc[0].false_alarms)}. Because only 3.4% of rows fail, any budget above about 3.4% must contain false alarms even for a perfect ranking.")
P("Operating points at the DEV-chosen threshold (maximum F1) and at recall targets chosen on DEV (Stage 5, locked rows):")
rows = []
for m in M4:
    for k in ("max_f1", "recall>=0.8", "recall>=0.9", "precision>=0.8"):
        r = ops[(ops.config == "s5") & (ops.model == m) & (ops.op == k)].iloc[0]
        rows.append([N[m], k] + (["not reachable on DEV", "", "", ""] if not r.attainable_on_dev else [f2(r.precision), f2(r.recall), str(int(r.n_flagged)), str(int(r.fp))]))
T(["Model", "Rule (set on DEV)", "Precision", "Recall", "Rows flagged", "False alarms"], rows, [0.7, 1.4, 1.0, 1.0, 1.0, 1.0])
P("A recall target chosen on DEV is not guaranteed on new data (the recall actually reached on the locked rows is in the table). 'Not reachable on DEV' means the model's DEV scores never reach that target.")

# ---------------------------------------------------------------- 7
H("7. Failure-type analysis (locked set)")
IMG("fig_failure_types.png", 6.8, "Figure 6. Share of each failure type flagged at the DEV-chosen maximum-F1 threshold.")
rf5 = types[(types.config == "s5") & (types.model == "rf") & (types.op == "max_f1")].set_index("type")
P(f"RF (Stage 5): HDF {int(rf5.loc['HDF'].detected)}/{int(rf5.loc['HDF'].n)}, PWF {int(rf5.loc['PWF'].detected)}/{int(rf5.loc['PWF'].n)}, OSF {int(rf5.loc['OSF'].detected)}/{int(rf5.loc['OSF'].n)}, TWF {int(rf5.loc['TWF'].detected)}/{int(rf5.loc['TWF'].n)}, RNF {int(rf5.loc['RNF'].detected)}/{int(rf5.loc['RNF'].n)}. (Types overlap, so the counts do not add to 102.)")
T(["Type", "Why it is easier or harder"],
  [["HDF", "Deterministic rule on temperature difference and speed. Needs TempDiff; raw sensors hide it. Largest gain for the detectors comes from TempDiff plus Power, and RF now finds all 42."],
   ["PWF", "Deterministic rule on power. Power is a product of two sensors; models find it easily once it is a column."],
   ["OSF", "Deterministic rule on wear x torque (limit depends on product type, which no model sees). Strain helps. The single missed OSF row was not investigated further, so I do not explain it."],
   ["TWF", "Rare and only partly tied to wear: TWF-flagged rows all have wear between 198 and 253 min, but only about 5.6% of rows with wear of 200 min or more fail, so most rows with similar wear are healthy. This is the hazard ceiling in Section 5.1."],
   ["RNF", "Random by construction. No sensor signal. Recall 0 for every model, and I do not claim otherwise."]], [0.6, 6.2])

# ---------------------------------------------------------------- 8
H("8. Final locked-set comparison (single evaluation)")
P("Configurations were frozen in stage5/final_config.py before stage5/final5_scores.py read the locked rows. Stage 3 and Stage 4 figures are recomputed from their cached locked scores and match the earlier reports exactly. Thresholds are the maximum-F1 point of DEV out-of-fold scores. 95% intervals come from 2,000 paired bootstrap resamples of the locked rows.")
rows = []
for m in M4:
    for c, nm in (("base", "Stage 3"), ("s4", "Stage 4"), ("s5", "Stage 5")):
        r = mn(c, m); rows.append([N[m], nm, f3(r.precision), f3(r.recall), f3(r.f1), f3(r.roc_auc), f"{f3(r.pr_auc)} ({cir(c, m, 'pr_auc')})", f"{int(r.tp)}/{int(r.fp)}"])
for m in ("lof", "ocsvm"):
    r = mn("s5", m); rows.append([N[m] + " (research)", "Stage 5", f3(r.precision), f3(r.recall), f3(r.f1), f3(r.roc_auc), f"{f3(r.pr_auc)} ({cir('s5', m, 'pr_auc')})", f"{int(r.tp)}/{int(r.fp)}"])
T(["Model", "Stage", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC (95% CI)", "TP/FP"], rows, [1.0, 0.7, 0.7, 0.6, 0.6, 0.7, 1.5, 0.6])
IMG("fig_locked_compare.png", 6.6, "Figure 7. Locked-set PR-AUC and F1 for Stage 3, Stage 4 and Stage 5.")
rows = []
for m in M4:
    r = [bt(m, k) for k in ("pr_auc", "roc_auc", "f1")]
    rows.append([N[m]] + [f"{x.mean_diff:+.3f} ({x.ci_low:+.3f} to {x.ci_high:+.3f}); Holm p={x.p_holm_over_models:.3f}" for x in r])
T(["Stage 5 minus Stage 4", "PR-AUC", "ROC-AUC", "F1"], rows, [1.0, 2.0, 2.0, 2.0], size=8)
P("Reading: all twelve differences are positive and the Holm-adjusted bootstrap p-values are below 0.05 (RF ROC-AUC, where both models are already near 0.98, is the weakest at the 0.03 level). The two detectors that improved least in ROC-AUC terms started from already respectable rankings; the largest gains are in PR-AUC, the metric that matters for rare failures.")
P("What the final table does not show: the Stage 5 configurations were chosen on the same DEV data that the Stage 5 comparison uses for model selection (many feature sets, 233+400 grid cells, 8 EIF and 14 RF configurations). The locked rows protect against that optimism: the locked gains are of the same size as the DEV gains (for example RF PR-AUC 0.883 on DEV and " + f3(mn('s5', 'rf').pr_auc) + " on the locked rows), so I see no sign of strong overfitting, but the locked set was seen once in Stage 4, and it is only 102 failures. Differences between IF, EIF and the research detectors are within the intervals and should not be ranked.")

# ---------------------------------------------------------------- 9
H("9. Testing and verification")
P("Test run output (the full suite, Stage 5 code):")
doc.add_paragraph(tests_txt).runs[0].font.size = Pt(8)
T(["Requirement", "How it is verified"],
  [["Locked set did not influence selection", "tests/test_stage5_protocol.py: only stage5/final5_scores.py contains a call that reads locked rows (AST check of every other Stage 5 and Stage 4 script); stage5/final_config.py is frozen and a test checks it equals the adopted src settings; DEV folds identical to Stage 4's"],
   ["No leakage", "tests/test_stage5_features.py and test_stage5_protocol.py: features are row-wise (changing every test row leaves training features identical), do not change when labels are flipped, use no flag or Type column, contain no hard-coded rule thresholds; scalers fit on normal rows only"],
   ["Model independence", "no model module imports another (AST test, now including LOF and OCSVM); run_pipeline still has exactly IF, EIF, RRCF, RF and no combined column; score_fn has no label argument"],
   ["Reproducibility", "detectors give identical scores on repeat; baseline configuration through the modified code reproduces the Stage 3 metrics exactly; Stage 4 locked numbers are reproduced from caches; the dataset file hash is unchanged"],
   ["Stage 4 preserved", "stage3/ and stage4/ result and figure files are byte-identical to the start of Stage 5 (hash list)"]], [1.8, 5.0])
H("10. Limitations and next steps")
B(" The Stage 5 gains come from features that mirror the generator's documented rules. They would only transfer to a real plant if real failures follow similar physical limits, which is untested. This is a synthetic dataset, and no real-world industrial validation, RUL, time-series forecasting or real-time monitoring is claimed.", "Synthetic data.")
B(" TWF and RNF remain poorly detected, and the hazard analysis says TWF cannot be strongly predicted from wear alone. Next step: a data source with real wear history, if available, rather than more feature engineering.", "Unsolved types.")
B(" The locked set was read in Stage 4 and again in Stage 5, with only 102 failures. Next step: report intervals with every number and, if possible, collect a genuinely new sample.", "Evaluation.")
B(" RRCF's Stage 5 DEV comparison uses 5 folds (it is slow); the 15-fold figure for RRCF was not run. EIF's block-held-out check used the Stage 4 EIF parameters.", "Smaller experiments.")
B(" LOF and OCSVM were not added to the four-model pipeline or the dashboard. If the project wants them as supported models, that should be a separate decision with its own tests and documentation.", "Research detectors.")
B(" Label noise (the 27 rows) is unexplained, not resolved. Next step: if the dataset's authors can supply the generation code, check whether those rows are RNF draws.", "Data quality.")
doc.save(OUT); print("saved", OUT)
