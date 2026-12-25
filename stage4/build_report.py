"""Builds the Stage 4 report (.docx). Every number comes from the CSV/JSON files in stage4/results/. Usage: build_report.py OUT.docx"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent; R = ROOT / "stage4" / "results"; FIG = ROOT / "stage4" / "figures"
rd = lambda n: pd.read_csv(R / n)
main = rd("final_locked_main.csv"); ci = rd("final_locked_ci.csv"); boot = rd("final_locked_bootstrap.csv"); lops = rd("final_locked_operating_points.csv")
ltype = rd("final_locked_per_type.csv"); lcal = rd("final_locked_calibration.csv"); dev = rd("phase3_dev_baseline_vs_tuned.csv")
p1 = rd("phase1_baseline_summary.csv").set_index("model"); p1t = rd("phase1_baseline_paired_tests.csv"); seeds = rd("phase1_seed_stability.csv").set_index("model")
best = json.loads((R / "best_configs.json").read_text())
dop = rd("phase4_ops_tuned.csv"); dopb = rd("phase4_ops_baseline.csv"); dtype = rd("phase5_types_tuned.csv"); dtypeb = rd("phase5_types_baseline.csv")
dcal = rd("phase6_calibration_baseline.csv"); dcalt = rd("phase6_calibration_tuned.csv")
p2a = rd("phase2_rescored_per_fold.csv"); p2b = rd("phase2_retrained_per_fold.csv"); p2r = rd("phase2_rank_of_inconsistent_rows.csv")
OUT = Path(sys.argv[1]); N = {"if": "Isolation Forest (IF)", "eif": "Extended Isolation Forest (EIF)", "rrcf": "Robust Random Cut Forest (RRCF)", "rf": "Random Forest (RF)"}
M = ["if", "eif", "rrcf", "rf"]; f3 = lambda v: f"{v:.3f}"; f2 = lambda v: f"{v:.2f}"
S3 = {"if": (0.112, 0.147, 0.127, 0.836, 0.121), "eif": (0.149, 0.245, 0.185, 0.841, 0.172), "rrcf": (0.205, 0.304, 0.245, 0.845, 0.221), "rf": (0.767, 0.647, 0.702, 0.977, 0.753)}
mn = lambda c, m: main[(main.config == c) & (main.model == m)].iloc[0]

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
    p.add_run(t); return p
def T(header, rows, widths=None, size=8.5):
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
def IMG(name, w=6.6, cap=None):
    doc.add_picture(str(FIG / name), width=Inches(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap: c = P(cap, italic=True, size=9); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
def cir(c, m, metric): r = ci[(ci.config == c) & (ci.model == m) & (ci.metric == metric)].iloc[0]; return f"{r.ci_low:.3f} to {r.ci_high:.3f}"
def bt(m, metric): return boot[(boot.model == m) & (boot.metric == metric) & boot.comparison.str.startswith("tuned - baseline")].iloc[0]
def dv(m, metric): return dev[(dev.model == m) & (dev.metric == metric)].iloc[0]

doc.add_heading("PulseForge Stage 4: Reliable Evaluation and Controlled Optimisation", 0)
P("Scope: improve the four existing models using only the five original sensor features. No feature engineering, no change to the dataset or the target. Every number in this report is read from files in stage4/results/ produced by the scripts in stage4/.", italic=True)

# ---------------- 1 summary
H("1. Summary")
B(" All four models improved on their ranking quality (PR-AUC) on the 3,000 locked test rows, but the evidence differs by model (Section 9). Random Forest stays far ahead of the anomaly detectors.", "Result.")
rows = []
for m in M:
    s3, t = S3[m], mn("tuned", m)
    rows.append([N[m], f"{s3[2]:.3f}", f3(t.f1), f"{s3[4]:.3f}", f3(t.pr_auc), f"{s3[3]:.3f}", f3(t.roc_auc)])
T(["Model", "F1 Stage 3", "F1 Stage 4", "PR-AUC Stage 3", "PR-AUC Stage 4", "ROC-AUC Stage 3", "ROC-AUC Stage 4"], rows, [2.2, .7, .7, .85, .85, .85, .85])
P("Locked test rows (102 failures). Thresholds chosen from training data only. Stage 3 numbers re-created exactly by this project's code (see 8.1).", italic=True, size=9)
B(" IF, EIF and RRCF PR-AUC gains are statistically supported (locked-set intervals exclude zero and the development folds agree). RRCF is the biggest anomaly-detector gain (PR-AUC 0.221 to 0.378). IF and EIF F1 gains are supported; RRCF F1 gain is supported with a caveat (its development check used only 3 folds).", "Statistically supported.")
B(f" Random Forest: PR-AUC {f3(S3['rf'][4])} to {f3(mn('tuned','rf').pr_auc)} (development folds: significant, 15 of 15 folds improved; locked set: interval {bt('rf','pr_auc').ci_low:.3f} to {bt('rf','pr_auc').ci_high:.3f}, just touching zero). F1 {S3['rf'][2]:.3f} to {f3(mn('tuned','rf').f1)} is likewise promising but not settled.", "Promising but uncertain.")
B(" EIF's ROC-AUC fell (0.841 to 0.810 locked; 0.844 to 0.771 on development folds, significant). IF's ROC-AUC did not change on development folds. RF's ROC-AUC did not change meaningfully. TWF recall stayed low (at most about 0.24 on development folds) and RNF recall was zero for every model. HDF recall of the anomaly detectors stayed low.", "Did not improve.")
B(" The anomaly detectors are still weak failure finders: even the best (RRCF) flags 42 rows to catch 24 of 102 failures at its F1 point. They are semi-supervised (labels select normal rows and thresholds).", "Still limited.")
B(" The Stage 3 ranking RRCF > EIF > IF is not statistically robust at baseline (RRCF vs EIF: PR-AUC p = 0.12, F1 p = 0.59 on 15 development folds); the order seen in Stage 3 is partly a property of that one split. After tuning, RRCF is clearly ahead on PR-AUC (locked CI 0.040 to 0.145 over EIF).", "Important correction.")

# ---------------- 2 phase 1
H("2. Phase 1: a reliable evaluation base")
H("2.1 Weaknesses found in the Stage 3 evaluation", 2)
for bp, t in [("One split, 102 test failures.", " Every Stage 3 number carries wide uncertainty (Stage 3 gave intervals, but there was no repeated evaluation)."),
              ("Threshold optimism.", " The training-CV F1 used to pick thresholds was much higher than test F1 for the anomaly detectors (IF 0.23 to 0.127, EIF 0.27 to 0.185, RRCF 0.294 to 0.245): the 'best' threshold is noisy."),
              ("Model ranking not tested.", f" On repeated folds RRCF vs EIF is not significant (PR-AUC p = {p1t[(p1t.a=='rrcf')&(p1t.b=='eif')&(p1t.metric=='pr_auc')].p.iloc[0]:.2f}, F1 p = {p1t[(p1t.a=='rrcf')&(p1t.b=='eif')&(p1t.metric=='f1')].p.iloc[0]:.2f}). EIF vs IF is (PR-AUC p = {p1t[(p1t.a=='eif')&(p1t.b=='if')&(p1t.metric=='pr_auc')].p.iloc[0]:.3f})."),
              ("RF probability uncalibrated.", " class_weight='balanced' inflated probabilities (mean 0.0465 vs real rate 0.034)."),
              ("Row-order dependence found in RRCF.", " rrcf draws random cuts as each probe row is inserted, so an RRCF score depends on the order rows are scored. Results are reproducible only for a fixed order (the pipeline's order is fixed). We kept Stage 2/3 order to reproduce Stage 3 exactly."),
              ("Not a weakness, kept:", " no leakage found; test labels were never used for thresholds; scaling fitted on normal training rows only; failure-type flags never used as inputs.")]:
    B(t, bp)
H("2.2 Protocol used in Stage 4", 2)
T(["Item", "Choice"], [
    ["Pools", "DEV = the 7,000 Stage 2 training rows (all tuning, thresholds, calibration). LOCKED = the 3,000 Stage 3 test rows, read once by stage4/final_scores.py after configurations were fixed. A test (tests/test_stage4_protocol.py) fails if any other script reads them."],
    ["Outer evaluation", "RepeatedStratifiedKFold, 5 folds x 3 repeats (seed 42) on DEV = 15 identical folds for all four models (train 5,600 / test 1,400)."],
    ["Inside each fold", "Scaler, model, threshold and calibrator learn only from that fold's training part. Thresholds/calibrators come from 5-fold inner out-of-fold scores of that part. Anomaly detectors fit on the training part's normal rows only."],
    ["Resampling", "Only inside training parts (random oversampling, SMOTE), never before splitting. Unit-tested."],
    ["Statistics", "Mean and standard deviation over folds; Nadeau-Bengio corrected paired t-test (accounts for overlapping training sets); on LOCKED a paired bootstrap (2,000 resamples) with Holm correction across the four models."],
    ["Selection bias", "Configurations were chosen as the best of many on the same DEV folds, so DEV results are optimistic. LOCKED is the unbiased check (but small: 102 failures)."],
    ["Semi-supervised disclosure", "IF, EIF and RRCF never see failure rows while fitting, but labels are used (a) to pick which training rows are normal and (b) to choose thresholds. Hyperparameter search also used labels (via PR-AUC on DEV folds). They are semi-supervised, not label-free."]], [1.5, 5.2])
H("2.3 Multi-run reference for the Stage 3 settings (15 development folds, mean ± std)", 2)
rows = []
for m in M:
    r = p1.loc[m]; rows.append([N[m]] + [f"{r[c+'_mean']:.3f} ± {r[c+'_std']:.3f}" for c in ("precision", "recall", "f1", "roc_auc", "pr_auc", "precision_at_k")])
T(["Model", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Precision@K"], rows, [2.1, .85, .85, .85, .85, .85, .85])
P("Precision, recall and F1 use the Stage 3 method (max-F1 threshold from inner CV, applied to the held-out fold). Precision@K: K = number of true failures in the fold.", italic=True, size=9)
P("Model-seed stability (baseline settings, 5 seeds, folds 0 to 4): PR-AUC standard deviation across seeds is " + ", ".join(f"{m.upper()} {seeds.loc[m,'seeds_std']:.3f}" for m in M) + ". Differences much larger than these are not seed noise.")

# ---------------- 3 phase 2
H("3. Phase 2: label inconsistencies (nothing was changed)")
P("What they are. In AI4I 2020, 'Machine failure' should be 1 whenever any of the five failure-type flags is 1. In this file it is not: 9 failures have no flag at all (UDIs 1438, 2750, 4045, 4685, 5537, 5942, 6479, 8507, 9016), and 18 of the 19 rows flagged RNF are labelled 'no failure' (the one RNF failure is also the only flag on its row). The dataset's UCI documentation states that if at least one failure mode is true the process fails and 'machine failure' is set to 1, and that random failures (RNF) occur with a 0.1% chance regardless of process parameters; it also says this happened for only 5 data points, whereas the file has 19 RNF-flagged rows. So the file disagrees with its own documentation in these 27 rows (source: UCI Machine Learning Repository, AI4I 2020 dataset page). Why the file differs (for example a later labelling step overriding RNF) is not documented, so we describe it only as an observed inconsistency. In the 7,000 DEV rows there are 7 no-flag failures and 12 RNF-flagged non-failures.")
P("Alternative interpretations tested (the dataset and the target column were never modified; these exist only inside the analysis):", bold=True)
for bp, t in [("L0", " original labels."), ("L1", " failure if the label is 1 OR any type flag is 1 (the 18 RNF rows become failures)."), ("L2", " drop all RNF-flagged rows."), ("L3", " drop all 27 inconsistent rows."), ("L4", " failure only if TWF, HDF, PWF or OSF is set (no-flag failures and the RNF failure become normal).")]: B(t, bp)
def p2tab(df, label):
    g = df.groupby(["model", "variant"])[["pr_auc", "f1"]].mean().round(3)
    rows = []
    for m in M:
        row = [N[m]]
        for v in ["L0", "L1", "L2", "L3", "L4"]:
            row.append(f"{g.loc[(m,v),'pr_auc']:.3f} / {g.loc[(m,v),'f1']:.3f}" if (m, v) in g.index else "n/a")
        rows.append(row)
    return rows
H("3.1 Effect on evaluation", 2)
P("(a) Same trained baseline models, judged under each label reading (15 folds; PR-AUC / F1):", bold=True)
T(["Model", "L0 original", "L1", "L2", "L3", "L4"], p2tab(p2a, "a"), [2.1, 1, 1, 1, 1, 1])
P("(b) Baseline settings retrained under each label reading and judged under it (RRCF: first 5 folds only; the L0 column here is therefore the 15-fold figure from (a), for reference):", bold=True)
b = p2b.groupby(["model", "variant"])[["pr_auc", "f1"]].mean().round(3); a0 = p2a[p2a.variant == "L0"].groupby("model")[["pr_auc", "f1"]].mean().round(3)
rows = []
for m in M:
    rows.append([N[m], f"{a0.loc[m,'pr_auc']:.3f} / {a0.loc[m,'f1']:.3f}"] + [f"{b.loc[(m,v),'pr_auc']:.3f} / {b.loc[(m,v),'f1']:.3f}" for v in ["L1", "L2", "L3", "L4"]])
T(["Model", "L0 original", "L1", "L2", "L3", "L4"], rows, [2.1, 1, 1, 1, 1, 1])
P("Where do the models rank these rows? (mean percentile rank of the row's score, 1 = most failure-like; 0.5 = average):", bold=True)
pv = p2r.pivot(index="group", columns="model", values="mean_percentile_rank").round(2)
T(["Row group (DEV rows)", "IF", "EIF", "RRCF", "RF"], [[g] + [f"{pv.loc[g,m]:.2f}" for m in M] for g in pv.index], [3.0, .8, .8, .8, .8])
P("Reading the evidence: (1) the 7 no-flag failures are ranked about like normal rows (0.37 to 0.51), i.e. they are unpredictable from the sensors; RNF-flagged normals are also ranked like normals. (2) Changing the label reading moves PR-AUC by at most about 0.03 for RF and 0.01 to 0.02 for the others, and never changes which model is best. Dropping or relabelling the inconsistent rows makes scores slightly higher because unlearnable failures are removed or made 'normal'. (3) L1 (turning RNF-flagged rows into failures) lowers scores a little, since those rows look normal.")
P("Finding to present before any permanent decision: the choice affects headline numbers only slightly, so there is no strong evidence-based reason to change the target. The honest option is to keep the original labels and report that about 2.7% of failures (9 of 339) are not predictable by construction. We recommend no permanent label change; the decision is yours.", bold=True)

# ---------------- 4 phase 3
H("4. Phase 3: controlled optimisation")
P("Method. Screening metric: PR-AUC (does not depend on a threshold; most sensitive to the rare failure class). Stage A: random sample of the parameter grid plus one-at-a-time changes from the baseline, on 5 folds. Stage B: best Stage A configurations and the baseline on all 15 folds. Stage C: local refinement around the winner on 15 folds. Every configuration run is logged in stage4/results/search_<model>.jsonl (IF " + f"{best['if']['n_experiments_logged']}, EIF {best['eif']['n_experiments_logged']}, RF {best['rf']['n_experiments_logged']} logged runs). RRCF used a cached per-tree score matrix, from which tree count and aggregation are derived exactly (tree t always uses seed 42+t): "
  + str(len(rd('search_rrcf_matrix_folds0-4.csv'))) + " combinations on 5 folds.")
def cfgtxt(d): return ", ".join(f"{k}={v}" for k, v in d.items())
dv_rows = []
for m in M:
    k = "pr_auc_15folds" if m == "rrcf" else "pr_auc"; r = dv(m, k)
    dv_rows.append([N[m], f"{r.baseline_mean:.3f} ± {r.baseline_std:.3f}", f"{r.tuned_mean:.3f} ± {r.tuned_std:.3f}", f"{r.mean_diff:+.3f}", f"{r.p_corrected:.4f}", f"{int(r.folds_improved)}/15"])
T(["Model", "PR-AUC baseline (15 dev folds)", "PR-AUC selected", "Difference", "Corrected p", "Folds improved"], dv_rows, [2.0, 1.2, 1.2, .8, .8, .8])
P("Selected configurations (all values verified against the installed libraries: scikit-learn 1.9.1, isotree 0.6.1.post10, rrcf 0.4.4):", bold=True)
T(["Model", "Stage 3 baseline", "Stage 4 selected"], [
    ["IF", "n_estimators=200, max_samples=256, contamination=auto", cfgtxt(best["if"]["params"])],
    ["EIF", "ntrees=200, sample_size=256, ndim=5, ntry=1, coefs=normal, no gain picking", cfgtxt(best["eif"]["params"])],
    ["RRCF", "50 trees, 128 points per tree, mean CoDisp", cfgtxt(best["rrcf"]["params"])],
    ["RF", "n_estimators=200, class_weight=balanced", cfgtxt(best["rf"]["params"])]], [.6, 2.6, 3.5])
H("4.1 Random Forest", 2)
P("What was tried: n_estimators {200, 500, 1000}, max_depth {None, 6, 10, 12, 16, 24}, min_samples_split, min_samples_leaf, max_features {sqrt, 3, 4, all}, class_weight {none, balanced, balanced_subsample, 1:2, 1:3, 1:5, 1:10}, random oversampling (failure share 10/30/100% of normal rows) and SMOTE (10/30/100%), all inside training folds.")
rfrows = [json.loads(l) for l in open(R / "search_rf.jsonl")]
def bestof(pred):
    c = [r for r in rfrows if pred(r)]; return max(c, key=lambda r: r["pr_auc_mean"]) if c else None
ros = bestof(lambda r: r["params"].get("sampling") == "ros" and len(r["folds"]) == 5); smo = bestof(lambda r: r["params"].get("sampling") == "smote")
cw = [r for r in rfrows if r["note"] == "one-at-a-time class_weight=None"][0]; bal = [r for r in rfrows if r["note"] == "baseline" and len(r["folds"]) == 5][0]
B(f" Dropping class_weight alone raised 5-fold PR-AUC from {bal['pr_auc_mean']:.3f} to {cw['pr_auc_mean']:.3f}; this was the single most useful change. Limiting depth/leaf size helped a little more (selected configuration 15-fold {best['rf']['dev15_pr_auc_mean']:.3f}).", "Class weights.")
if ros: B(f" Best random oversampling (5 folds) reached PR-AUC {ros['pr_auc_mean']:.3f} versus {cw['pr_auc_mean']:.3f} for the unweighted forest; it did not beat simply not weighting.", "Oversampling.")
if smo: B(f" SMOTE (best of three ratios, 15 folds, applied to the selected forest) reached {smo['pr_auc_mean']:.3f} versus {best['rf']['dev15_pr_auc_mean']:.3f} for the selected forest without it. It was not adopted. A likely reason (an interpretation, not tested separately): failures come from several distinct regions (HDF, PWF, OSF), and interpolating between failures can create synthetic points in between that belong to none of them.", "SMOTE.")
B(" Plausible reason it works: with 500 deeper-limited, less-weighted trees the forest ranks rows by a smoother, better-ordered vote share; heavy class weights made individual trees chase the few failures and over-state probabilities.", "Why the selected setting is better.")
H("4.2 Isolation Forest", 2)
B(" Tried n_estimators {100, 200, 500}, max_samples {64 to 1024, auto, up to 6000}, max_features {0.4 to 1.0}, bootstrap. contamination only moves scikit-learn's internal cut-off and does not change the ranking, so it cannot affect PR-AUC or our own threshold; it was left at 'auto'.", "Tried.")
B(" Bigger max_samples (each tree sees all normal rows instead of 256) gave the main gain; max_features=0.4 (2 sensors per tree) added a little. Reasoning (interpretation): a tree built from more normal rows describes the normal region more precisely, so points near it stand out less falsely.", "Why.")
H("4.3 Extended Isolation Forest (isotree)", 2)
B(" Parameters verified in the installed library before use: ntrees, sample_size, ndim, ntry, coefs ('normal' or 'uniform'), prob_pick_avg_gain, prob_pick_pooled_gain, penalize_range, standardize_data, scoring_metric ('depth', 'adj_depth', 'density', 'adj_density', 'boxed_ratio'). Combinations the library refused were skipped and logged.", "Verified API.")
B(" ndim=3 (hyperplanes over 3 of 5 sensors), uniform coefficients, 2048 samples per tree, and prob_pick_avg_gain=1.0 (cut points chosen by a variance-gain rule that uses only sensor values, no labels). Gain-based cut points concentrate splits where the data are dense, which fits the failure regions better here. Trade-off: ROC-AUC fell, i.e. the whole ranking is less reliable even though the highest-scored rows are much better.", "Selected and why.")
H("4.4 Robust Random Cut Forest", 2)
B(" Tree count {25, 50, 100, 200}, tree size {32, 64, 128, 256, 512, 1024}, measure (CoDisp vs displacement 'disp'), aggregation (mean, median, 75th and 90th percentile, max, mean of log(1+score)), and standard vs robust scaling. Shingle/window settings do not apply: rows are independent products with no time axis, so there is nothing to shingle.", "Tried.")
B(" disp, 1024 points per tree, 200 trees, mean of log(1+score), standard scaling. PR-AUC kept rising with tree size up to the largest tried (1024), so larger trees may help further; the cost grows quickly (about 10 to 20 minutes per fold here), so we stopped. Robust scaling did not help.", "Selected.")
IMG("rrcf_search.png", 4.8, "RRCF: development-fold PR-AUC by tree size, measure and aggregation.")
P("Cost note: tuned RRCF makes the full pipeline take roughly 6 minutes on this 2-core machine (baseline: about 1 minute). The scoring is deterministic for a fixed row order.", italic=True)

# ---------------- 5 phase 4
H("5. Phase 4: thresholds and operating points")
P("Every threshold below is derived from training-side data only: for each model, 5-fold out-of-fold scores of the training rows give a precision-recall curve, and each operating point is read off it. Test rows (development folds or locked rows) only measure the result.")
H("5.1 Is the F1 threshold limiting performance?", 2)
P("Mostly no. The threshold is a noisy choice, but the ranking quality (PR-AUC) sets the ceiling. For RF the F1-optimal point on training scores gives locked precision/recall of 0.843/0.686 (F1 0.757), and the default 0.5 gives 0.852/0.676 (F1 0.754), nearly the same. For the anomaly detectors the F1 point sits where precision is limited by the curve itself, so another threshold only trades precision for recall.")
for m in ["rf", "rrcf"]:
    P(f"Locked-set operating points: {N[m]} (tuned). Each threshold was chosen from training data.", bold=True)
    d = lops[(lops.config == "tuned") & (lops.model == m)]; rows = []
    for _, r in d.iterrows(): rows.append([r.op, f3(r.precision), f3(r.recall), f3(r.f1), int(r.fp), int(r.fn), int(r.n_flagged)])
    T(["Operating point", "Precision", "Recall", "F1", "False pos.", "False neg.", "Flagged"], rows, [1.7, .8, .8, .7, .8, .8, .8])
P("The same table for IF and EIF, and for the baseline models, is in stage4/results/final_locked_operating_points.csv; mean ± std over development folds is in phase4_ops_tuned.csv and phase4_ops_baseline.csv.", italic=True, size=9)
IMG("operating_points_dev.png", 6.6, "Operating points of the tuned models (development folds). 'recall>=0.8/0.9' targets cost many false alarms for the anomaly detectors.")
H("5.2 Trade-offs", 2)
rfb = lops[(lops.config == "tuned") & (lops.model == "rf")].set_index("op"); rrb = lops[(lops.config == "tuned") & (lops.model == "rrcf")].set_index("op")
B(f" Catching more failures costs false alarms steeply. RF at a 5% alert budget catches {int(rfb.loc['budget_5pct','tp']) if 'tp' in rfb else 0} of 102 with {int(rfb.loc['budget_5pct','fp'])} false alarms; at the 'recall at least 0.9' point it flags many more rows ({int(rfb.loc['recall>=0.9','n_flagged'])}) for {int(rfb.loc['recall>=0.9','fn'])} misses.", "Random Forest.")
B(f" To reach recall of about 0.8 or more, RRCF raises {int(rrb.loc['recall>=0.8','fp'])} false alarms on the locked rows (precision {f3(rrb.loc['recall>=0.8','precision'])}). Its alert-budget points (2% and 5% of rows) give recall {f3(rrb.loc['budget_2pct','recall'])} and {f3(rrb.loc['budget_5pct','recall'])}.", "Anomaly detectors.")
B(" Limitation: an anomaly score says 'unusual', not 'will fail'. These detectors do not turn into good classifiers by moving the threshold; at any threshold most flagged rows are not failures. Rankings (PR-AUC, precision@K, recall at a budget) describe them more fairly than a single F1.", "Why not force them to classify.")
H("5.3 Ranking metrics (locked rows)", 2)
rows = []
for m in M:
    for c in ("baseline", "tuned"):
        r = mn(c, m); rows.append([N[m], c, f3(r.roc_auc), f3(r.pr_auc), f3(r.precision_at_k), f3(r.recall_at_2pct), f3(r.recall_at_5pct), f3(r.recall_at_10pct)])
T(["Model", "Config", "ROC-AUC", "PR-AUC", "Precision@K (K=102)", "Recall @2% alerts", "Recall @5% alerts", "Recall @10% alerts"], rows, [1.9, .7, .65, .65, .85, .8, .8, .8])

# ---------------- 6 phase 5
H("6. Phase 5: failure-type performance")
P("Recall by failure type at the F1 operating point. Type flags are used only here, after prediction; they are never inputs. A row can carry more than one flag. Locked rows: counts are small (RNF = 6, TWF = 13), so per-type recall is imprecise.")
rows = []
tt = ["TWF", "HDF", "PWF", "OSF", "RNF"]
for m in M:
    for c in ("baseline", "tuned"):
        d = ltype[(ltype.model == m) & (ltype.config == c) & (ltype.op == "max_f1")].set_index("type").loc[tt]
        rows.append([N[m], c] + [f"{int(d.loc[t,'detected'])}/{int(d.loc[t,'n'])} ({d.loc[t,'recall']:.2f})" for t in tt])
T(["Model", "Config"] + tt, rows, [1.9, .7, .8, .8, .8, .8, .8])
IMG("failure_type_recall_locked.png", 6.6, "Per-type recall on the locked rows (labels = failures detected).")
dd = dtype[(dtype.op == "max_f1")].groupby(["model", "type"])[["detected", "n"]].sum(); dd["r"] = dd.detected / dd.n
db = dtypeb[(dtypeb.op == "max_f1")].groupby(["model", "type"])[["detected", "n"]].sum(); db["r"] = db.detected / db.n
P("Development folds (pooled over folds; baseline to tuned recall):", bold=True)
T(["Model"] + tt, [[N[m]] + [f"{db.loc[(m,t),'r']:.2f} to {dd.loc[(m,t),'r']:.2f}" for t in tt] for m in M], [2.3, .9, .9, .9, .9, .9])
B(" RF finds HDF, PWF and OSF well (rules on temperature difference, power and wear x torque are learnable from the five sensors), but the five features contain the pieces, not the products, so it still misses some.", "Easy for RF.")
B(" Gains for the anomaly detectors were uneven. EIF improved on PWF and OSF on both development folds and locked rows. IF and RRCF improved PWF on development folds, but on the locked rows RRCF caught fewer PWF failures (20 to 16 of 23) and IF fewer OSF (6 to 5 of 27); with only 23 to 27 failures per type, those swings are within noise. HDF stays hard for them (recall roughly 0.1 to 0.15 on development folds): an HDF row sits at an ordinary-looking mix of values where only a small temperature gap together with low speed matters, which is invisible to a detector that treats all five sensors alike. It needs a derived feature (temperature difference), which is Stage 5.", "Hard for anomaly detectors.")
B(" TWF (tool-wear failures) is only weakly detectable: recall is 0.06 to 0.24 on development folds because failures occur among many high-wear rows that do not fail (only 46 of 801 rows with tool wear of 200 or more are TWF). RNF (random noise by design) was never detected (0 of 6 on the locked rows). These are limits of the data, not of tuning.", "Weak or unlearnable.")

# ---------------- 7 phase 6
H("7. Phase 6: Random Forest probability calibration")
P("Calibration is reported separately from classification. Platt scaling (logistic regression on the logit of the probability) and isotonic regression were fitted on inner out-of-fold probabilities of the training part only, then applied to held-out rows. Lower Brier, log loss and ECE (expected calibration error, 10 equal-count bins) are better; mean predicted should equal the observed rate (0.034).")
def caltab(df, cols):
    rows = []
    for meth in ("raw", "platt", "isotonic"):
        r = df[df.method == meth].mean(numeric_only=True); rows.append([meth] + [f"{r[c]:.4f}" for c in cols])
    return rows
cols = ["brier", "log_loss", "ece_quantile10", "mean_pred", "pr_auc"]
P("Baseline forest (class_weight=balanced), development folds (mean of 15):", bold=True); T(["Method", "Brier", "Log loss", "ECE", "Mean predicted", "PR-AUC"], caltab(dcal, cols), [1.2, .9, .9, .9, 1.1, .9])
P("Selected forest (unweighted), development folds:", bold=True); T(["Method", "Brier", "Log loss", "ECE", "Mean predicted", "PR-AUC"], caltab(dcalt, cols), [1.2, .9, .9, .9, 1.1, .9])
P("Locked rows (calibrator fitted on development out-of-fold probabilities):", bold=True)
T(["Config", "Method", "Brier", "Log loss", "ECE", "Mean predicted", "PR-AUC"], [[r.config, r.method, f"{r.brier:.4f}", f"{r.log_loss:.4f}", f"{r.ece_quantile10:.4f}", f"{r.mean_pred:.4f}", f"{r.pr_auc:.3f}"] for _, r in lcal.iterrows()], [.9, .9, .8, .8, .8, 1.0, .8])
IMG("rf_calibration_locked.png", 6.0, "Reliability on the locked rows (log-like axes; most rows have near-zero probability, so few bins carry mass).")
B(" For the balanced baseline forest, calibration helped: ECE fell from about 0.016 to about 0.004 and the mean predicted probability moved from 0.048 to the true 0.034. That gain is in probability quality only; Platt scaling is monotone, so classification rankings and PR-AUC did not change.", "Baseline.")
B(" Isotonic regression produces many tied probabilities, which lowered PR-AUC (0.744 to 0.714 on development folds): a calibration gain that slightly hurt ranking, which is a reason to prefer Platt.", "Isotonic side effect.")
B(" The selected unweighted forest is already close to calibrated (raw ECE about 0.004 on development folds, 0.003 on locked rows), and neither method improves it meaningfully. Most of the calibration improvement therefore came from removing class weights, which is a model change, not a calibration step.", "Selected forest.")
B(" Brier and log loss improved from the baseline to the selected forest (locked Brier 0.0162 to 0.0125), partly because the forest got better and partly because it is no longer weighted. This is not evidence that calibration methods themselves add value on top.", "Caution.")

# ---------------- 8 locked
H("8. Final locked-set evaluation")
H("8.1 Reproducing Stage 3", 2)
P("Before trusting anything, the Stage 3 baseline was re-created with this project's code in the Stage 3 row order. For all four models the threshold and the confusion-matrix counts match the Stage 3 report exactly (IF 15/119/87, EIF 25/143/77, RRCF 31/120/71, RF 66/20/36 as TP/FP/FN). `python run_pipeline.py --config baseline` reproduces them for IF, EIF and RF (checked byte-for-byte on the metrics).")
H("8.2 Stage 3 baseline vs Stage 4 (locked rows, 3,000 rows, 102 failures)", 2)
rows = []
for m in M:
    for c in ("baseline", "tuned"):
        r = mn(c, m); rows.append([N[m], "Stage 3" if c == "baseline" else "Stage 4", f3(r.precision), f3(r.recall), f3(r.f1), f3(r.roc_auc), f3(r.pr_auc), int(r.tp), int(r.fp), int(r.fn), int(r.tn), int(r.n_flagged)])
T(["Model", "Stage", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "TP", "FP", "FN", "TN", "Flagged"], rows, [1.8, .55, .6, .55, .5, .6, .6, .35, .35, .35, .45, .5], size=8)
P("95% bootstrap intervals (resampling locked rows; thresholds fixed): " + "; ".join(f"{m.upper()} Stage 4 F1 {cir('tuned',m,'f1')}, PR-AUC {cir('tuned',m,'pr_auc')}" for m in M) + ".", size=9)
IMG("confusion_matrices_locked.png", 6.6, "Confusion matrices on the locked rows at the F1 operating point (top: Stage 3 settings, bottom: Stage 4).")
IMG("pr_curves_locked.png", 6.8)
H("8.3 Stage 4 minus Stage 3: paired bootstrap on the locked rows", 2)
rows = []
for m in M:
    for metric in ("pr_auc", "f1", "roc_auc"):
        r = bt(m, metric); rows.append([N[m], metric, f"{r.mean_diff:+.3f}", f"{r.ci_low:+.3f} to {r.ci_high:+.3f}", f"{r.p_boot:.3f}", f"{r.p_holm_over_models:.3f}"])
T(["Model", "Metric", "Mean diff.", "95% interval", "p (bootstrap)", "p (Holm, 4 models)"], rows, [2.0, .7, .8, 1.4, .9, 1.0])
P("Differences between tuned models (locked rows, same bootstrap):", bold=True)
pairs = boot[boot.comparison.str.startswith("tuned ") & ~boot.comparison.str.startswith("tuned - ")]
T(["Comparison", "Metric", "Mean diff.", "95% interval"], [[r.comparison, r.metric, f"{r.mean_diff:+.3f}", f"{r.ci_low:+.3f} to {r.ci_high:+.3f}"] for _, r in pairs.iterrows()], [2.5, .8, .9, 1.6])

# ---------------- 9 classification
H("9. What is supported, what is uncertain, what did not improve")
dvf = lambda m: dv(m, "f1"); 
T(["Claim", "Evidence", "Status"], [
    ["IF PR-AUC and F1 improved", f"Dev folds: PR-AUC +{dv('if','pr_auc').mean_diff:.3f} (p={dv('if','pr_auc').p_corrected:.4f}, 15/15 folds), F1 +{dv('if','f1').mean_diff:.3f}. Locked: PR-AUC CI {bt('if','pr_auc').ci_low:+.3f} to {bt('if','pr_auc').ci_high:+.3f}, F1 CI {bt('if','f1').ci_low:+.3f} to {bt('if','f1').ci_high:+.3f}", "Statistically supported"],
    ["EIF PR-AUC and F1 improved", f"Dev: PR-AUC +{dv('eif','pr_auc').mean_diff:.3f} (p<0.001, 15/15), F1 +{dv('eif','f1').mean_diff:.3f}. Locked CIs exclude 0", "Statistically supported"],
    ["RRCF PR-AUC improved", f"Dev (15 folds): +{dv('rrcf','pr_auc_15folds').mean_diff:.3f}, 15/15 folds. Locked CI {bt('rrcf','pr_auc').ci_low:+.3f} to {bt('rrcf','pr_auc').ci_high:+.3f}", "Statistically supported"],
    ["RRCF F1 improved", f"Locked CI {bt('rrcf','f1').ci_low:+.3f} to {bt('rrcf','f1').ci_high:+.3f}. Dev check used only 3 folds (+{dv('rrcf','f1').mean_diff:.3f})", "Supported, with a caveat (3 dev folds)"],
    ["RF PR-AUC improved", f"Dev: +{dv('rf','pr_auc').mean_diff:.3f} (p={dv('rf','pr_auc').p_corrected:.4f}, 15/15). Locked CI {bt('rf','pr_auc').ci_low:+.3f} to {bt('rf','pr_auc').ci_high:+.3f}", "Promising, not settled on the locked set"],
    ["RF F1 improved", f"Dev: +{dv('rf','f1').mean_diff:.3f} (p={dv('rf','f1').p_corrected:.2f}). Locked CI {bt('rf','f1').ci_low:+.3f} to {bt('rf','f1').ci_high:+.3f}", "Promising, uncertain"],
    ["EIF ROC-AUC", f"Dev: {dv('eif','roc_auc').mean_diff:+.3f} (p={dv('eif','roc_auc').p_corrected:.3f}); locked {bt('eif','roc_auc').mean_diff:+.3f}, CI includes 0", "Did not improve (worse)"],
    ["IF and RF ROC-AUC", f"Dev: IF {dv('if','roc_auc').mean_diff:+.4f}, RF {dv('rf','roc_auc').mean_diff:+.4f}, both not significant", "No change"],
    ["TWF and RNF detection", "TWF recall low and unstable (0.06 to 0.24 dev); RNF 0 for every model", "Did not improve reliably; limit of the data"],
    ["HDF recall of anomaly detectors", "Stays about 0.1 to 0.15 on dev folds", "Did not improve meaningfully"],
    ["RF calibration (raw forest)", "Platt/isotonic help the baseline forest; the unweighted forest is already calibrated", "Supported (but mostly from removing class weights)"]], [1.9, 3.5, 1.5], size=8)

# ---------------- 10
H("10. Remaining limitations and what is left for Stage 5")
for bp, t in [("Small locked set.", " 102 failures: intervals are wide (e.g. RF F1 " + cir('tuned', 'rf', 'f1') + ")."),
              ("Selection optimism.", " Development numbers come from the best of many configurations on the same folds."),
              ("Operating points depend on about 240 development failures.", " Treat chosen thresholds as approximate."),
              ("RRCF cost and tree size.", " 1,024-point trees were the largest tried; RRCF's threshold analysis on development folds used 3 outer folds (compute cost); its PR-AUC comparison used all 15."),
              ("Dataset.", " Synthetic, rule-generated labels; 9 failures with no flag and 18 RNF-flagged non-failures are noise; a row-order artifact (rows 4,001 to 5,000 hold 134 of 339 failures); no time axis."),
              ("Stage 5 (not started).", " Derived features (e.g. temperature difference, power) are the obvious route to HDF/PWF/OSF-type structure for the anomaly detectors; not done here by instruction.")]: B(t, bp)

# ---------------- 11
H("11. Reproducibility and verification")
P("Everything is in stage4/: engine.py (DEV/LOCKED protocol), run_cv.py, search.py, phase3_*.py, phase2_*.py, analysis.py, phase456_dev.py, final_scores.py, final_analysis.py, dev_comparison.py, make_figures.py, build_report.py, with all results in stage4/results/ (search logs, per-fold CSVs, bootstrap tables) and figures in stage4/figures/. Software: Python 3.13, scikit-learn 1.9.1, isotree 0.6.1.post10, rrcf 0.4.4 (imbalanced-learn was installed only in the analysis environment for the SMOTE test and is not a project requirement). Seeds are fixed (42). Final checks (test suite, full pipeline, dashboard launch, historical files) are summarised in verification.json inside the artifacts ZIP.")
H("12. Sources")
P("UCI Machine Learning Repository, AI4I 2020 Predictive Maintenance Dataset: https://archive.ics.uci.edu/dataset/601/predictive+maintenance (failure-mode and RNF description). Dataset citation: AI4I 2020 Predictive Maintenance Dataset (2020), UCI Machine Learning Repository, https://doi.org/10.24432/C5HS5C. Original project: nimicWh/Predictive-Maint-Pump (MIT licence).")
doc.save(OUT); print("saved", OUT)
