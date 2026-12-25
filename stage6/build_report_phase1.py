"""Builds the Phase 1 report (DOCX) from Stage 6 DEV result CSVs. Stage 5 locked numbers are quoted as historical text only."""
import pandas as pd
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
R = Path("stage6/results/phase1"); F = Path("stage6/figures/phase1")
doc = Document(); doc.styles["Normal"].font.size = Pt(10.5)

def H(t, l=1): doc.add_heading(t, l)
def P(t): doc.add_paragraph(t)
def B(t): doc.add_paragraph(t, style="List Bullet")
def T(df, fmt=3):
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
    for i, c in enumerate(df.columns): t.rows[0].cells[i].text = str(c)
    for r in df.itertuples(index=False):
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = "" if pd.isna(v) else (f"{v:.{fmt}f}" if isinstance(v, float) else str(v))
    doc.add_paragraph()
def IMG(n, w=5.6): doc.add_picture(str(F/n), width=Inches(w))

doc.add_heading("PulseForge Stage 6, Phase 1 Report", 0)
P("Ensembles, type-aware detection, feature candidates and threshold optimisation on the AI4I 2020 dataset. Author: Vivek Ranjan Upadhyay. "
  "Everything here uses the 7,000-row DEV split only. The 3,000-row locked set was NOT read in Stage 6 (it was already read twice in Stage 4 and 5). "
  "Stage 5 locked-set numbers appear only as historical evidence and were not recomputed.")

H("1. Summary in simple words")
B("Ensembles: no ensemble beat plain Random Forest. Combining the three anomaly detectors gave only a tiny, statistically unsupported gain over the best detector (RRCF).")
B("Type-aware: giving the model the product Type (L/M/H), or training one model per Type, did not meet the predeclared rule. Per-Type thresholds helped only Isolation Forest, the weakest model.")
B("Feature candidates: five new features were proposed; three were redundant and two were scored; none improved any model. All are rejected and documented.")
B("Thresholds: the choice of threshold changes the precision/recall trade-off a lot. Random Forest keeps high precision up to about 0.8 recall; the anomaly detectors do not.")
B("Nothing changed in the existing AI4I models, configs, pipeline or dashboard. A negative result is a valid result, and these are reported as such.")

H("2. Common method (all four experiments)")
P("Data: DEV rows only (7,000). Nested scoring: 5 outer folds from the first repeat of the Stage 4 split. For each model and fold, the model is scored on the outer-train part with 5 inner folds (out-of-fold scores, used for weights, score normalisation and thresholds) and then refitted on the whole outer-train part and scored on the outer-test part (used only for evaluation). So weights and thresholds never see the rows they are evaluated on. "
  "Models use the frozen Stage 5 configs: IF/RRCF/RF on F8 (RotSpeed, ToolWear, TempDiff, Power, Strain), EIF on F7 (F8 plus Torque). Anomaly detectors are fitted on normal rows only; RF is supervised. "
  "Results pool the 5 outer-test parts (about 7,000 rows, 237 failures). Confidence intervals come from a paired bootstrap (2,000 resamples) with Holm correction for multiple comparisons.")

H("3. Experiment 1: Ensemble learning")
P("Objective: test whether combining IF, EIF, RRCF and RF improves on the best single model. Existing models remain independent; ensembles are new, separate methods. Methods were declared before running: soft mean of percentile-normalised scores, PR-AUC-weighted mean, stacked logistic regression, and votes (majority, any, 2-of-4, all) using each model's own max-F1 threshold. "
  "Rule: 'supported' only if the PR-AUC gain has bootstrap CI above 0, Holm p<0.05 and the F1 CI upper bound is at least 0.")
s = pd.read_csv(R/"ensemble_summary.csv")[["method", "pr_auc_pooled", "roc_auc_pooled", "tp", "fp", "fn", "precision", "recall", "f1", "false_alarm_rate"]]
T(s); IMG("ensemble_prauc.png")
b = pd.read_csv(R/"ensemble_bootstrap.csv"); b = b[b["is_predeclared_reference"]][["method", "reference", "d_pr_auc", "d_pr_auc_lo", "d_pr_auc_hi", "p_holm", "d_f1", "verdict_vs_reference"]]
T(b)
o = pd.read_csv(R/"ensemble_error_overlap.csv", index_col=0)
P("Failure coverage (pooled DEV outer-test): " + "; ".join(f"{k}: {int(v)}" for k, v in o["count"].items()) + ".")
P("Findings: (1) No ensemble is supported. Every ensemble that includes RF is significantly worse than RF alone, because averaging in weaker scores dilutes RF. (2) Detector-only ensembles (soft mean, weighted, stacked) gain about +0.01 PR-AUC over RRCF, with CIs that include zero, so 'not supported'. (3) Voting rules only choose a point on the same trade-off: any-of-4 gets 0.84 recall at 191 false alarms, all-of-4 gets 0.97 precision at 0.30 recall. (4) RF finds 64 failures that no detector finds, while detectors find only 8 that RF misses, so the detectors add little new information on this dataset.")
P("Limitation: 5 folds, one dataset, RF is much stronger than the detectors, so ensembles have little room to help.")

H("4. Experiment 2: Type-aware detection")
P("Objective: check whether product Type (L/M/H) changes behaviour and whether using it helps. Type is available at inference time, so no target leakage. Parts: A performance by Type; B per-Type thresholds; C Type as input (dummy columns); D one model per Type; E feature behaviour by Type. Rule for C/D: PR-AUC gain of at least 0.01 and corrected paired p<0.05.")
c = pd.read_csv(R/"type_composition.csv", index_col=0).reset_index().rename(columns={"index": "Type"}); T(c)
T(pd.read_csv(R/"type_performance.csv")[["model", "type", "n", "failures", "roc_auc", "pr_auc", "precision", "recall", "f1", "fp", "fn"]]); IMG("type_prauc.png")
P("Per-Type thresholds (part B):"); T(pd.read_csv(R/"type_thresholds.csv")[["model", "variant", "tp", "fp", "fn", "precision", "recall", "f1", "d_f1_vs_global", "d_f1_lo", "d_f1_hi", "verdict"]])
v = pd.concat([pd.read_csv(R/f"type_variants_{m}.csv") for m in ["rf", "if", "eif", "rrcf"]])
P("Type as input / separate model per Type (parts C and D):"); T(v[["model", "variant", "folds", "base_pr_auc", "variant_pr_auc", "gain", "p_raw"]])
P("Findings: (1) Type H has only 14 failures in DEV, so all Type H numbers are very uncertain (wide CIs). (2) Random Forest type-as-input gives +0.015 PR-AUC (mainly Type M) but p about 0.09, so it does not meet the rule and is NOT adopted. (3) Separate models per Type and Type-as-input are worse for IF/EIF. (4) Per-Type thresholds are 'supported' for IF only (+0.040 F1, CI 0.011 to 0.069); for EIF, RRCF and RF they are not supported. This is not applied to the pipeline because IF is the weakest model and the Type H groups are tiny; it is recorded as an observation.")
P("Limitation: small subgroup sizes, especially H. This is not evidence of real-world Type effects.")

H("5. Experiment 3: Advanced feature engineering")
P("Objective: test five candidate features, each added alone to the frozen base set (TempDiff, Power and Strain are untouched): TempDiff/RotSpeed, log1p(ToolWear), Torque/RotSpeed, ToolWear squared, Process/Air temperature ratio. "
  "Acceptance rule: PR-AUC gain of at least 0.01, Holm p<0.05 across all candidate-model tests, and block-held-out CV not worse by more than 0.01. A candidate is first rejected as redundant if its |Pearson| correlation with a base column exceeds 0.95 (for RF also |Spearman| above 0.999, since trees ignore monotone transforms). "
  "This redundancy rule was amended once, before any candidate except TempDiff/RotSpeed on IF was scored; the first version is kept in the *_rule_v1 files.")
fr = pd.read_csv(R/"features_redundancy.csv"); T(fr.iloc[:, :8] if fr.shape[1] > 8 else fr)
fx = pd.concat([pd.read_csv(R/f"features_{m}.csv") for m in ["if", "eif", "rf", "rrcf"]])
T(fx[["model", "candidate", "redundant", "base_pr_auc", "cand_pr_auc", "gain", "p_raw"]]); IMG("feature_gains.png")
P("Findings: every scored candidate lowered PR-AUC (IF and EIF significantly for some). All five are rejected for all four models and documented as unsuccessful. Block-CV was not needed because no candidate reached a gain of 0.01. RRCF used the cheaper screening config on 5 folds, so RRCF results are less precise.")
P("Limitation: only five hand-chosen candidates were tried; this does not prove no useful feature exists.")

H("6. Experiment 4: Threshold optimisation")
P("Objective: show how the decision threshold changes precision, recall, false alarms and cost. Thresholds are chosen on inner out-of-fold scores and applied to the outer-test part. Rules: max F1 (the existing rule), max F2, max F0.5, recall at least 0.8 or 0.9, precision at least 0.5, cost-based (FN costs 10x or 50x a false alarm), and alert budgets of 2% or 5% of rows.")
tr = pd.read_csv(R/"thresholds_rules.csv")[["model", "rule", "tp", "fp", "fn", "precision", "recall", "f1", "false_alarm_rate"]]; T(tr)
IMG("threshold_tradeoff.png"); IMG("pr_curves.png")
P("Findings: (1) The existing max-F1 rule is a reasonable default. (2) For RF, a recall of 0.9 costs about 243 false alarms instead of 24 (precision falls from 0.89 to 0.47). (3) The detectors cannot reach recall 0.8 without precision below 0.25. (4) The right threshold depends on the relative cost of a missed failure versus a false alarm; the cost curve file (thresholds_cost_curve.csv) gives the numbers. The cost ratios are illustrative assumptions, not real maintenance costs.")
P("Limitation: pooled over 5 folds on DEV; no confirmation on locked data (by design).")

H("7. Historical reference (not recomputed)")
P("Stage 5 locked-set results, reported earlier and unchanged: IF PR-AUC 0.427 / F1 0.442, EIF 0.466 / 0.488, RRCF 0.635 / 0.560, RF 0.916 / 0.884. Stage 6 DEV numbers above are not directly comparable, because the evaluation sets and the number of folds differ.")

H("8. Files")
P("New (all under stage6/ or tests/): stage6/{__init__,integrity,engine6,nested_scores,thresholds,ensemble,type_aware,feature_candidates,make_figures_phase1,build_report_phase1}.py, tests/test_stage6_protocol.py, tests/test_stage6_phase1.py, plus stage6/results, stage6/cache, stage6/figures. Existing files modified: none.")
doc.save("PulseForge_Stage6_Phase1_Report.docx"); print("saved")
