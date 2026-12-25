"""Stage 6 Phase 3, AI4I TWF investigation: figures and the DOCX report. Reads only DEV result files of this workstream (plus the Phase 1/2 cached DEV scores for the PR curves).
Usage: python -m stage6.phase3.twf_ai4i.report   (writes PulseForge_Stage6_Phase3_TWF_AI4I_Report.docx in the project root)"""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from sklearn.metrics import precision_recall_curve
from stage6 import engine6 as E
from stage6.phase3.twf_ai4i.audit import load, OUT
from stage6.phase3.twf_ai4i.model_behaviour import pooled, NAMES

FIG = E.FIG / "phase3" / "twf_ai4i"; FIG.mkdir(parents=True, exist_ok=True); C = {"IF": "#4C78A8", "EIF": "#72B7B2", "RRCF": "#F58518", "RF": "#54A24B", "bench": "#C0504D"}
csv = lambda n: pd.read_csv(OUT / n)
def save(n): plt.tight_layout(); plt.savefig(FIG / n, dpi=160); plt.close()

def figures():
    h = csv("twf_hazard_by_wear.csv"); x = np.arange(len(h)); fig, ax = plt.subplots(figsize=(7.5, 4)); ax.bar(x, h.twf_rate * 100, color="#9AA5B1"); ax.errorbar(x, h.twf_rate * 100, yerr=[(h.twf_rate - h.rate_ci_lo) * 100, (h.rate_ci_hi - h.twf_rate) * 100], fmt="none", ecolor="k", capsize=3)
    ax.set_xticks(x); ax.set_xticklabels([f"{b}\nn={r}, TWF={t}" for b, r, t in zip(h.wbin, h.rows, h.twf)], fontsize=6.5); ax.set_ylabel("TWF rate (%)  (95% exact interval)"); ax.set_title("TWF rate by ToolWear (DEV rows). No TWF below ToolWear 200."); save("twf_hazard_by_wear.png")
    d = load(); reg = d.ToolWear >= 190; fig, ax = plt.subplots(figsize=(7, 4)); bins = np.arange(190, 260, 5)
    ax.hist(d.ToolWear[reg & (d.y == 0)], bins, density=True, alpha=.6, color="#9AA5B1", label="healthy rows"); ax.hist(d.ToolWear[d.TWF == 1], bins, density=True, alpha=.6, color=C["bench"], label="TWF rows (33)"); ax.set_xlabel("ToolWear"); ax.set_ylabel("density"); ax.legend(); ax.set_title("ToolWear in the high-wear region"); save("twf_wear_distribution.png")
    y = d.y.to_numpy(); tw = d.TWF.to_numpy() == 1; bench = pd.read_csv(E.CACHE / "phase3" / "twf_ai4i" / "wear_benchmark_oof_scores.csv").set_index("row_index").loc[d.row_index]["wear_logistic"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for m in E.MODELS:
        s, _ = pooled(m, y); p, r, _ = precision_recall_curve(tw, s); ax.plot(r, p, color=C[NAMES[m]], label=NAMES[m])
    p, r, _ = precision_recall_curve(tw, bench); ax.plot(r, p, color=C["bench"], lw=2, label="wear-only logistic (empirical benchmark)"); ax.axhline(tw.mean(), color="k", ls=":", lw=.8); ax.set_xlabel("TWF recall"); ax.set_ylabel("TWF precision"); ax.set_ylim(0, .5); ax.legend(fontsize=8); ax.set_title("TWF precision-recall (DEV, out-of-fold; dotted = base rate)"); save("twf_pr_curves.png")
    b = csv("twf_model_behaviour.csv").iloc[:4]; x = np.arange(4); fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(x - .2, b.twf_recall_at_clean_threshold, .4, label="TWF rows", color=C["bench"]); ax.bar(x + .2, b.other_failure_recall_at_clean_threshold, .4, label="other failure rows", color="#9AA5B1")
    ax.set_xticks(x); ax.set_xticklabels(b.model); ax.set_ylabel("recall at the clean max-F1 threshold"); ax.legend(); ax.set_title("Same threshold, different failure types"); save("twf_recall_vs_other.png")
    ri = csv("twf_region_information.csv"); fig, ax = plt.subplots(figsize=(7.5, 4)); lab = [f"{m}\n{s.replace('_', ' ')}" for m, s in zip(ri.model, ri.input_set)]; x = np.arange(len(ri))
    ax.bar(x - .2, ri.cv_auc_wear_only, .4, label="ToolWear only", color="#9AA5B1"); ax.bar(x + .2, ri.cv_auc_with_other_inputs, .4, label="ToolWear + other inputs", color="#4C78A8"); ax.axhline(.5, color="k", lw=.7); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7); ax.set_ylim(.4, .9)
    ax.set_ylabel("cross-validated AUC for TWF"); ax.legend(); ax.set_title("Inside ToolWear >= 190 (888 rows, 33 TWF): other inputs add nothing"); save("twf_region_information.png")

def build():
    figures(); doc = Document(); doc.styles["Normal"].font.size = Pt(10.5)
    H = lambda t, l=1: doc.add_heading(t, l); P = lambda t: doc.add_paragraph(t); B = lambda t: doc.add_paragraph(t, style="List Bullet")
    def T(df, fmt=3):
        t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
        for i, c in enumerate(df.columns): t.rows[0].cells[i].text = str(c)
        for r in df.itertuples(index=False):
            cells = t.add_row().cells
            for i, v in enumerate(r): cells[i].text = "" if pd.isna(v) else (f"{v:.{fmt}f}" if isinstance(v, float) else str(v))
        doc.add_paragraph()
    IMG = lambda n, w=6.0: doc.add_picture(str(FIG / n), width=Inches(w))
    mb = csv("twf_model_behaviour.csv").set_index("model"); wb = csv("twf_wear_benchmark.csv").set_index("benchmark"); ri = csv("twf_region_information.csv"); rt = csv("twf_region_feature_tests.csv")
    doc.add_heading("PulseForge Stage 6, Phase 3, Part 1: AI4I Tool Wear Failure (TWF) Investigation", 0)
    P("Author: Vivek Ranjan Upadhyay. DEV rows only (7,000 rows, 33 TWF rows). The locked set was not read; no model, configuration, dataset or earlier result was changed. TWF analysis is on the AI4I 2020 synthetic dataset and says nothing about real machines.")
    H("1. Summary in simple words")
    B(f"TWF is hard to detect with these models, and the data explains why. In DEV there are only 33 TWF rows (0.47% of rows). All of them have ToolWear from 203 to 253. Below ToolWear 200 there are none; above it about 5% of rows are TWF and the rate is about 9-17% above wear 220 (very few rows there).")
    B(f"At each model's normal threshold they find very few of them: IF {int(mb.loc['IF','twf_flagged'])}, EIF {int(mb.loc['EIF','twf_flagged'])}, RRCF {int(mb.loc['RRCF','twf_flagged'])}, RF {int(mb.loc['RF','twf_flagged'])} of 33. The same RF finds {mb.loc['RF','other_failure_recall_at_clean_threshold']:.0%} of the other failure types.")
    B(f"An empirical benchmark that uses ToolWear alone ranks TWF clearly better than any of the four models (TWF PR-AUC {mb.loc['wear-only logistic (benchmark)','twf_pr_auc']:.2f} against {mb.loc['RF','twf_pr_auc']:.2f} for RF and about 0.015 for the three detectors; the difference interval excludes zero for every model). Even the benchmark is weak in absolute terms: a yes/no alarm at ToolWear >= 200 catches every DEV TWF row but 94% of its {int(wb.loc['rule_wear_ge_200 (as a yes/no alarm)','alerts'])} alerts are false.")
    B("Inside the high-wear region no other input separates TWF rows from healthy rows: none of the other inputs differs after Holm correction, and adding all other inputs to wear does not improve cross-validated AUC beyond what shuffled inputs give. So within this dataset TWF looks like a random event that becomes possible once wear passes about 200, which matches how the dataset is described. This is evidence of a dataset limit, not proof that no better detector can exist.")
    B("Practical reading: with these columns, TWF can only be treated as a wear-threshold maintenance warning (replace tools before wear reaches about 200), not as something the anomaly models can predict.")
    H("2. Method and data")
    P("All numbers are recomputed on the 7,000 DEV rows. The earlier Stage 5 audit of TWF used all 10,000 rows, including locked ones, and is kept only as history. "
      "Model behaviour comes from the cached Phase 1 out-of-fold scores and clean max-F1 thresholds of the frozen Stage 5 models; nothing was refitted. The ToolWear region used below (>= 190) was fixed in advance as a round number below the lowest DEV TWF wear (203). "
      "The constant 200 in the yes/no alarm comes from the dataset's published description of tool wear failures (and was also visible in the Stage 5 all-row audit), so it is a known property of this synthetic generator, not something learned from DEV alone. The isotonic and logistic benchmarks are learned from DEV training folds only.")
    H("3. Data audit")
    T(csv("twf_counts.csv")); T(csv("twf_hazard_by_wear.csv")); IMG("twf_hazard_by_wear.png", 6.2); T(csv("twf_wear_summary.csv"), 1); IMG("twf_wear_distribution.png", 5.2)
    ro = csv("twf_row_order_test.csv").iloc[0]
    P(f"Row-order artefact: TWF rows are spread evenly across the file order (variance of counts per 500-row block {ro.observed:.2f} against {ro.permutation_mean:.2f} expected by chance, p = {ro.permutation_p_two_sided:.2f}), so unlike some other failures there is no sign of clustering by row position. "
      "30 of the 33 TWF rows are TWF only; 3 also carry another failure flag. TWF rows are slightly more common among Type H machines (6 of 705 against 19 of 4,217 for L) but the counts are too small to conclude anything.")
    H("4. Empirical wear-only benchmark")
    P("This is an empirical benchmark measured on 33 rows with its own uncertainty. It is not a theoretical upper limit: other estimators, extra information or more data could change it. It is an investigative probe and is not added to PulseForge.")
    wbk = csv("twf_wear_benchmark.csv"); T(wbk.iloc[:3].dropna(axis=1, how="all")); T(wbk.iloc[3:].dropna(axis=1, how="all"))
    H("5. How the four models treat TWF")
    T(mb.reset_index()[["model", "twf_pr_auc", "twf_pr_auc_ci_lo", "twf_pr_auc_ci_hi", "d_pr_auc_vs_wear_only_benchmark", "d_ci_lo", "d_ci_hi", "twf_roc_auc_vs_healthy", "twf_recall_at_5pct_alerts", "twf_recall_at_10pct_alerts"]])
    T(mb.reset_index()[["model", "twf_flagged", "twf_recall_at_clean_threshold", "other_failure_recall_at_clean_threshold", "healthy_false_alarm_rate", "region_auc_twf_vs_other_rows_in_region", "spearman_score_vs_wear_all_rows", "spearman_score_vs_wear_in_region"]])
    IMG("twf_pr_curves.png", 5.8); IMG("twf_recall_vs_other.png", 5.0); T(csv("twf_recall_by_wear_band.csv"))
    P("Observations. (1) For TWF all four models are far below the wear-only benchmark in PR-AUC. RF ranks TWF rows well against healthy rows (ROC-AUC 0.96, close to the benchmark's 0.98) but its probabilities for them are low (mean 0.13), so at its failure threshold it flags only 2. "
      "(2) RF's score follows wear inside the high-wear region (Spearman 0.71), which is how it ranks TWF at all. The three detectors barely follow wear overall (near 0 Spearman) because they score unusual combinations, not high wear alone. "
      "(3) RF's two catches are both TWF rows that also carry another failure flag (OSF; PWF+OSF). The extra rows the detectors catch are mostly at ToolWear 232 to 234, plus a few at 209 to 218. Row-by-row results are in twf_rows_detail.csv.")
    T(csv("twf_rf_shap_region.csv")); P("RF SHAP (Phase 2 out-of-fold table): in the high-wear region the main push for TWF rows is ToolWear, but healthy rows with ToolWear >= 200 receive almost the same push, so wear alone does not separate them. This describes the model, not causes.")
    H("6. Does anything besides wear carry TWF information?")
    T(rt[["feature", "median_twf", "median_healthy", "auc_twf_vs_healthy", "p_raw", "p_holm"]]); T(ri); IMG("twf_region_information.png", 5.8)
    P("Only ToolWear differs between TWF and healthy rows in the region (Holm-corrected). With cross-validation, adding the other inputs to wear does not help beyond what randomly shuffled inputs would add (permutation p-values 0.38 to 0.48). Strain contains wear (Strain = ToolWear x Torque), so the test was repeated without it: without wear and Strain the remaining inputs are at chance (AUC about 0.52 for logistic regression). "
      "The random forest results are noisy (wear-only AUC 0.63 against 0.79 for the logistic model) because 33 positive rows are too few for it.")
    H("7. Dataset limitations and what they imply")
    for t in ["Only 33 TWF rows in DEV, so every TWF statistic has a wide interval; differences smaller than those intervals are not meaningful.",
              "AI4I is synthetic. The data description says TWF happens when the tool is replaced or fails at a wear value chosen at random in a fixed window, so the data contain no signal for it beyond wear. A real machine could behave differently; nothing here is evidence about real machines.",
              "The dataset has no timeline of cutting events, replacements or vibration, so the models cannot see degradation, only the single wear counter.",
              "The models were tuned for failures of any kind (Stage 4/5), so TWF, a minority type with weak signal, gets low scores. Retuning for TWF was not attempted: the wear-only benchmark reaches a PR-AUC of only about 0.06 to 0.13 here, and trying many settings on 33 rows invites overfitting.",
              "Pooled scores come from five fold models; PR-AUC differences between very low values (0.014 vs 0.033) should not be over-read.",
              "The separate NASA Milling experiment (Part 2) uses real sensor signals for tool wear. Its results are kept separate and do not validate or improve anything here."]: B(t)
    H("8. Tests and integrity")
    ip = E.RESULTS / "integrity" / "verify_before_phase3.json"
    if ip.exists():
        v = json.loads(ip.read_text()); P(f"Integrity manifest before Phase 3: {v['protected_files']} files (original project, Phase 1 and Phase 2). After this workstream: changed {len(v['changed'])}, missing {len(v['missing'])}. New files are Phase 3 only.")
    tp = OUT / "test_summary.txt"
    P(tp.read_text() if tp.exists() else "Test results: see delivery message.")
    doc.save("PulseForge_Stage6_Phase3_TWF_AI4I_Report.docx"); print("saved")

if __name__ == "__main__": build()
