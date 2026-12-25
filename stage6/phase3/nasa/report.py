"""Stage 6 Phase 3, NASA Milling experiment: figures + DOCX report built ONLY from the real result files of this workstream (stage6/results/phase3/nasa/).
Usage: python -m stage6.phase3.nasa.report   (writes PulseForge_Stage6_Phase3_NASA_Milling_Report.docx in the project root)"""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from stage6.phase3.nasa import data as D, labels as L, experiments as X

RES = D.RES; FIG = D.ROOT / "stage6" / "figures" / "phase3" / "nasa"; FIG.mkdir(parents=True, exist_ok=True)
NM = {"if": "IF", "eif": "EIF", "rrcf": "RRCF", "rf": "RF", "prevalence": "train-prevalence (artifact)", "run_order": "run order", "operating_conditions": "op. conditions"}
COL = {"IF": "#4C78A8", "EIF": "#72B7B2", "RRCF": "#F58518", "RF": "#54A24B", "train-prevalence (artifact)": "#BAB0AC", "run order": "#9D755D", "op. conditions": "#B07AA1"}
ORDER = ["if", "eif", "rrcf", "rf", "prevalence", "run_order", "operating_conditions"]
csv = lambda n: pd.read_csv(RES / n)
def save(n): plt.tight_layout(); plt.savefig(FIG / n, dpi=160); plt.close()

def figures():
    meta, _ = D.load_runs(D.RAW / "mill.mat"); R = pd.read_csv(X.CACHE / "nasa_run_scores.csv"); M = csv("nasa_main_results.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for c, g in meta.dropna(subset=["VB"]).groupby("case"): ax.plot(g.order_in_case, g.VB, marker="o", ms=3, lw=1, color="#4C78A8" if g.material.iloc[0] == 1 else "#F58518", alpha=.7)
    for t, ls in ((0.2, ":"), (0.3, "-"), (0.4, "--")): ax.axhline(t, color="k", ls=ls, lw=.9)
    ax.set_xlabel("position of the run inside its case"); ax.set_ylabel("flank wear VB (mm)"); ax.set_title("Wear grows with use: each line = one case (blue cast iron, orange steel)"); save("nasa_wear_curves.png")
    m3 = M[M.threshold_mm == 0.3].set_index("model").loc[ORDER]; fig, ax = plt.subplots(figsize=(7.5, 4)); x = np.arange(len(m3)); lab = [NM[m] for m in m3.index]
    ax.bar(x, m3.pr_auc, color=[COL[l] for l in lab]); ax.errorbar(x, m3.pr_auc, yerr=[m3.pr_auc - m3.pr_auc_ci_lo, m3.pr_auc_ci_hi - m3.pr_auc], fmt="none", ecolor="k", capsize=3, lw=1)
    ax.axhline(m3.prevalence.iloc[0], color="k", ls=":", lw=.9); ax.text(len(x) - .5, m3.prevalence.iloc[0] + .01, "true chance level = share of worn runs (0.479)", ha="right", fontsize=8); ax.set_xticks(x); ax.set_xticklabels([l.replace(" (artifact)", "\n(artifact)") for l in lab], fontsize=7)
    ax.set_ylabel("PR-AUC (95% case-bootstrap interval)"); ax.set_title("Worn = VB >= 0.3 mm, 146 runs, leave-one-case-out"); save("nasa_pr_auc_main.png")
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharex=True)
    for ax, k, ttl in ((axs[0], "pr_auc", "PR-AUC"), (axs[1], "roc_auc", "ROC-AUC")):
        for m in ORDER:
            g = M[M.model == m].sort_values("threshold_mm"); ax.plot(g.threshold_mm, g[k], marker="o", color=COL[NM[m]], label=NM[m], lw=1.6 if m in ("if", "eif", "rrcf", "rf") else 1, ls="-" if m in ("if", "eif", "rrcf", "rf") else "--")
        ax.set_xticks([0.2, 0.3, 0.4]); ax.set_xlabel("worn threshold (mm)"); ax.set_title(ttl)
    axs[1].axhline(.5, color="k", lw=.6); axs[0].plot(M[M.model == "if"].sort_values("threshold_mm").threshold_mm, M[M.model == "if"].sort_values("threshold_mm").prevalence, color="k", ls=":", lw=.9, label="share worn"); axs[0].legend(fontsize=7); save("nasa_threshold_sensitivity.png")
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True); r3 = R[R.threshold_mm == 0.3]
    for ax, m in zip(axs, ("rf", "eif", "run_order")):
        g = r3[r3.model == m]; ax.scatter(g.VB, g.score, s=12, c=np.where(g.material == 1, "#4C78A8", "#F58518"), alpha=.8); ax.axvline(.3, color="k", lw=.8); ax.set_title(NM[m]); ax.set_xlabel("measured VB (mm)")
        t = g.decision_threshold.median(); ax.axhline(t, color="r", ls=":", lw=.8)
    axs[0].set_ylabel("held-out score (red dotted = median threshold)"); save("nasa_scores_vs_wear.png")
    pc = csv("nasa_per_case_roc.csv"); p = pc[pc.threshold_mm == 0.3].pivot(index="case", columns="model", values="roc_auc")[["if", "eif", "rrcf", "rf", "run_order"]]; fig, ax = plt.subplots(figsize=(6.2, 5.2)); im = ax.imshow(p.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(p.shape[1])); ax.set_xticklabels([NM[c] for c in p.columns], fontsize=8); ax.set_yticks(range(len(p))); ax.set_yticklabels(p.index, fontsize=8); ax.set_ylabel("held-out case")
    for i in range(p.shape[0]):
        for j in range(p.shape[1]): v = p.values[i, j]; ax.text(j, i, "-" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7, color="w" if (np.isnan(v) or v < .6) else "k")
    ax.set_title("ROC-AUC inside each case\n(worn = VB >= 0.3 mm)", fontsize=9); plt.colorbar(im, ax=ax, fraction=.04); save("nasa_per_case_roc.png")

def build():
    figures(); M = csv("nasa_main_results.csv"); P = csv("nasa_paired_differences.csv"); V = csv("nasa_data_validation.csv"); S = csv("nasa_case_summary.csv"); CH = csv("nasa_exclusion_check.csv"); CC = csv("nasa_chance_level_comparison.csv"); PD = csv("nasa_prevalence_baseline_diagnostic.csv"); PK = csv("nasa_pooling_check.csv"); cfg = json.load(open(RES / "nasa_config.json"))
    tests = (RES / "test_summary.txt").read_text().strip().splitlines()[-1] if (RES / "test_summary.txt").exists() else "not run"; ver = json.load(open(RES / "verify_phase3_final.json")) if (RES / "verify_phase3_final.json").exists() else {}
    doc = Document(); doc.styles["Normal"].font.size = Pt(10.5)
    H = lambda t, l=1: doc.add_heading(t, l); P_ = lambda t: doc.add_paragraph(t); B = lambda t: doc.add_paragraph(t, style="List Bullet")
    def SIMPLE(t): p = doc.add_paragraph(); r = p.add_run("In simple words: "); r.bold = True; p.add_run(t)
    def T(df, fmt=3):
        t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
        for i, c in enumerate(df.columns): t.rows[0].cells[i].text = str(c)
        for r in df.itertuples(index=False):
            cells = t.add_row().cells
            for i, v in enumerate(r): cells[i].text = ("" if pd.isna(v) else (f"{v:.{fmt}f}" if isinstance(v, float) else str(v)))
        for row in t.rows:
            for c in row.cells:
                for p in c.paragraphs:
                    for r in p.runs: r.font.size = Pt(8)
    F = lambda n, w=6.2: doc.add_picture(str(FIG / n), width=Inches(w))
    g = lambda m, t=0.3, k="pr_auc": float(M[(M.model == m) & (M.threshold_mm == t)][k].iloc[0]); pd_ = lambda a, b, t=0.3: P[(P.model_a == a) & (P.model_b == b) & (P.threshold_mm == t)].iloc[0]
    doc.add_heading("PulseForge - Stage 6, Phase 3, Part 2: NASA Milling external experiment (version 2, corrected interpretation)", 0)
    P_("Author: Vivek Ranjan Upadhyay. Separate research track on tool wear. It uses a different dataset, different features, different model settings and different metrics from the AI4I work, and it makes no claim about AI4I.")
    H("1. Summary (read this first)")
    B(f"Question: when asked to flag milling runs whose tool is worn (flank wear VB >= 0.3 mm), how well do the four PulseForge model types - Isolation Forest (IF), Extended Isolation Forest (EIF), Robust Random Cut Forest (RRCF) and Random Forest (RF) - work on real vibration, acoustic-emission and motor-current data? Every number comes from leave-one-case-out testing, so the tool being tested was never seen in training.")
    B(f"The supervised Random Forest was clearly the best of the four: PR-AUC {g('rf'):.2f} (95% interval {g('rf', k='pr_auc_ci_lo'):.2f}-{g('rf', k='pr_auc_ci_hi'):.2f}) against a true chance level of {g('rf', k='prevalence'):.3f} (the share of worn runs); the interval lies far above it.")
    B(f"The three healthy-only anomaly detectors were above chance at 0.3 and 0.4 mm but weak: PR-AUC IF {g('if'):.2f}, EIF {g('eif'):.2f}, RRCF {g('rrcf'):.2f}; ROC-AUC about 0.70. They were statistically indistinguishable from one another, and at 0.2 mm the RRCF result cannot be separated from chance. They are not good enough to use as a worn-tool alarm here.")
    d = pd_("rf", "run_order"); B(f"An honest caution: a trivial baseline that only knows how many runs the tool has already done in its case reached PR-AUC {g('run_order'):.2f}. The RF's advantage over it is {d.pr_auc_diff:.2f} (interval {d.pr_lo:.2f} to {d.pr_hi:.2f}) at 0.3 mm and its interval includes zero at 0.2 and 0.4 mm. So the sensors help, but this data cannot show that they add much beyond 'the tool has been used for a while'.")
    B("Only 16 cases (tools) exist and the wear label is defined by me from VB, so these results are indicative, not proof. No claim of industrial validity, remaining-useful-life prediction, real-time monitoring or deployment is made.")
    H("1.1 What changed in version 2 (please read)", 2)
    P_("Version 1 of this report is preserved unchanged in the project history and in the backup. Version 2 changes interpretation and wording only. No experiment was rerun, no model or setting changed, and the original result files (nasa_main_results.csv, nasa_paired_differences.csv, nasa_per_case_roc.csv) are byte-identical. Three new files were computed from the already saved scores: nasa_chance_level_comparison.csv, nasa_prevalence_baseline_diagnostic.csv (+ per-case file) and nasa_pooling_check.csv.")
    B("Baseline correction: version 1 called PR-AUC 0.399 'guessing'. The correct chance level is the share of worn runs, 0.479. 0.399 is what the 'prevalence' baseline happened to score, and that is an artifact of leave-one-case-out (section 5.0). All comparisons 'against guessing' are now made against 0.479 (or 0.5 for ROC-AUC).")
    B("The old 'detector vs prevalence' differences were too large by about 0.08 and are removed from the main table; the chance-level table replaces them. Conclusion changes: RF and run order are clearly above chance at every threshold; IF and EIF too; RRCF is above chance at 0.3 and 0.4 mm but not established at 0.2 mm (interval -0.04 to 0.18).")
    B("Pooling caveat added (section 5.4). RF-vs-detector and RF-vs-run-order results are unchanged.")
    H("2. Objective and motivation")
    P_("AI4I is synthetic. The NASA Milling data (UC Berkeley BEST Lab, A. Agogino and K. Goebel, 2007; NASA Ames Prognostics Data Repository) comes from real milling experiments with sensors, so it shows what happens when the same model families meet messy physical signals. The objective is NOT to improve AI4I numbers. It is to test, with strict case-level separation, how adaptable each model type is.")
    SIMPLE("AI4I was a clean exam written by a computer. NASA Milling is a real lab experiment. We ask whether the same four kinds of model still work, and we report honestly where they do not.")
    H("3. Dataset structure and validation")
    P_("The file was supplied by you as mill.zip (SHA-256 recorded in nasa_config.json). It contains mill.mat (a 1x167 MATLAB struct array) and Readme.pdf. It was extracted safely (only expected file types, no unsafe paths), is never modified, and is read by stage6/phase3/nasa/data.py.")
    T(V.assign(note=V.get("note")).fillna("").astype(str).rename(columns={"check": "check", "documented": "documented", "found": "found", "ok": "ok", "note": "note"}), 3)
    H("3.1 The discrepancy and the approved exclusion", 2)
    P_("The experiment stopped on first loading because one run does not have 9,000 samples per channel: case 12, run 1 has 15,360 samples on all six channels. All other 166 runs have 9,000. I did not change the assumption silently; I reported it and you approved Option 1: exclude only that run. It also has no VB measurement. The loader now excludes exactly that run, only if it really deviates, and raises an error for any other deviating run or if the approved run is not found. The raw file is untouched.")
    T(CH.astype(str))
    P_("Effect of the exclusion: the run has no VB, so it can be neither a healthy training run for IF/EIF/RRCF (needs VB < 0.15) nor a labelled run for RF, the thresholds or the evaluation (needs a measured VB). It could therefore not have contributed to any fit, threshold or metric; the evaluation covers exactly the 146 runs with measured VB. One side effect was handled on purpose: run positions inside a case (used by the run-order baseline) are computed on the full 167-run file before dropping, so excluding case 12 run 1 does not shift the positions of its neighbours.")
    P_("Counts to keep apart: 167 runs in the file; 166 structurally valid runs kept; 20 of those have no VB; 146 have a measured VB and are the only runs ever evaluated or labelled.")
    H("3.2 Other observations (kept, not hidden)", 2)
    B("21 runs in the whole file have no VB (the Readme says VB was not measured after every run). They stay unlabelled: never interpolated or guessed.")
    B("9 runs have VB exactly 0.00 mm (first runs of cases with a new tool). The Readme does not say whether 0.00 is measured or nominal. They are kept and labelled healthy; under any worn threshold they are 'not worn', so the label is the same either way, but they also count as healthy fit runs for the detectors.")
    B("One run (case 13, run 15) has VB 1.53 mm, far beyond the usual wear limit. It is kept and labelled worn at every threshold.")
    B("Case 6 has a single run (VB 0.00), so it can never contain worn runs; it contributes only as a healthy example. Cases 15 and 16 have no healthy runs (VB < 0.15), so they contribute nothing to detector fitting.")
    B("No NaN/inf signal values and no flat (zero-variance) channels were found. The sampling rate (250 Hz) and the 9,000-sample length are taken from the dataset description; 250 Hz is not verifiable from the file itself.")
    H("Case summary", 2); T(S, 2); F("nasa_wear_curves.png")
    H("4. Labels, features and methodology")
    H("4.1 Labels", 2)
    P_("The dataset has no 'worn / healthy' label. I defined one from VB before seeing any result: worn = VB >= 0.3 mm (primary), with 0.2 mm and 0.4 mm as sensitivity checks. For fitting the anomaly detectors, 'healthy' means VB < 0.15 mm. Runs between 0.15 mm and the worn threshold count as 'not worn' in evaluation but are never used to fit a detector.")
    SIMPLE("Nobody told us which runs are worn, so I drew the line at 0.3 mm of measured wear and then checked that moving the line to 0.2 or 0.4 does not change the story.")
    H("4.2 Features", 2)
    P_(f"{cfg['n_features']} features per run = 13 statistics x 6 channels, computed from that run's own signals only (mean, standard deviation, rms, peak, peak-to-peak, skewness, kurtosis, crest factor, spectral centroid, and the share of spectral energy in four bands: 0-10, 10-30, 30-60, 60-125 Hz). They were chosen in advance as generic condition-monitoring statistics. No feature selection was done. Because each row uses only its own run, no information can flow between runs or cases during feature extraction.")
    H("4.3 Models and protocol", 2)
    P_("Model code is reused from PulseForge; the settings are NASA-specific, declared in advance and not tuned (nasa_config.json). IF, EIF and RRCF are fitted on healthy runs of the training cases only, scaled with statistics of those runs only, and score how unlike healthy a run is. RF is supervised and is fitted on all labelled training runs. Three baselines show what 'no real information' looks like: prevalence (the worn share of the training cases; not a constant overall, see 5.0), run order inside the case, and operating conditions (depth of cut, feed, material).")
    B("Leave-one-case-out: 16 outer folds; in each, one entire case is held out. An assertion checks that the held-out case never enters any fit, scaling or healthy set.")
    B("The decision threshold (maximum F1) is chosen on inner leave-one-case-out scores inside the training cases, never on the held-out case.")
    B("Metrics are pooled over all held-out runs; confidence intervals come from a case-level bootstrap (whole cases resampled) because runs in one case are strongly related.")
    SIMPLE("We pretend each tool is brand new: train on 15 tools, test on the 16th, repeat 16 times. Thresholds are picked without peeking at the tool being tested.")
    H("5. Results (primary threshold: VB >= 0.3 mm)")
    cols = ["model", "pr_auc", "pr_auc_ci_lo", "pr_auc_ci_hi", "roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi", "precision", "recall", "f1", "fp", "fn"]
    m3 = M[M.threshold_mm == 0.3].set_index("model").loc[ORDER].reset_index()[cols]; T(m3.assign(model=m3.model.map(NM)), 3); F("nasa_pr_auc_main.png")
    P_("PR-AUC (precision-recall area) cares about finding worn runs without too many false alarms; 0.479 is what guessing gives. ROC-AUC is the chance that a random worn run scores higher than a random not-worn run (0.5 = guessing). Precision, recall, F1, fp and fn use the threshold chosen on the training cases.")
    SIMPLE(f"(Reference: guessing = 0.479.) RF finds most worn tools with relatively few false alarms (precision {g('rf', k='precision'):.2f}, recall {g('rf', k='recall'):.2f}). The three detectors catch about 85-90% of worn runs but about 40-45% of their alerts are false alarms. The 'operating conditions' row sits at chance, which shows that the machine settings alone tell us nothing.")
    H("5.0 Why 0.479 and 0.399 are different numbers", 2)
    P_("0.479 is the share of worn runs among the 146 evaluated runs. A score with no information has an expected PR-AUC equal to that share, so 0.479 is the chance level (random scores on these labels gave about 0.496; the tiny excess is an estimator effect). The 'prevalence' baseline is NOT a constant score: in each leave-one-case-out fold it outputs the worn share of the 15 training cases, which gives 15 different values (0.451 to 0.500). When a case with a lot of wear is held out, the training share becomes lower, so the baseline gives its runs lower scores. Across the 16 held-out cases the correlation between the held-out worn share and the score is -0.72. After pooling, the baseline therefore ranks worn runs slightly BELOW unworn ones, giving PR-AUC 0.399 and ROC-AUC 0.35, both below chance. It is an artifact of the protocol, not a measure of guessing.")
    T(PD.assign(value=PD.value.round(3)), 3)
    SIMPLE("Guessing scores 0.479. The 'prevalence' row scored lower only because of how the test is built: it gets punished when the held-out tool is more worn than average. So read every model against 0.479, not 0.399.")
    H("5.1 Is one model really better than another? (paired case bootstrap)", 2)
    P_("This analysis only re-uses the scores already computed (nasa_paired_differences.csv); no model was refitted. A difference whose interval contains 0 is not established.")
    T(P[(P.threshold_mm == 0.3) & (P.model_b != "prevalence") & (P.model_a != "prevalence")].round(3).rename(columns={"threshold_mm": "thr", "model_a": "A", "model_b": "B"}), 3)
    P_("Comparisons with the 'prevalence' baseline were removed from this table (see 5.0); they are replaced by the chance-level table below. The removed rows remain in the saved file.")
    B(f"RF beats each anomaly detector: PR-AUC difference {P[P.model_a == 'rf'][P.model_b.isin(['if', 'eif', 'rrcf'])].pr_auc_diff.min():.2f} to {P[P.model_a == 'rf'][P.model_b.isin(['if', 'eif', 'rrcf'])].pr_auc_diff.max():.2f} across all models and thresholds; every interval is above zero (lowest lower limit {P[P.model_a == 'rf'][P.model_b.isin(['if', 'eif', 'rrcf'])].pr_lo.min():.2f}).")
    B("IF, EIF and RRCF cannot be separated from one another.")
    H("Against true chance (PR-AUC minus worn share; ROC-AUC minus 0.5; case-bootstrap 95% interval)", 2)
    cc = CC[CC.model.isin(["if", "eif", "rrcf", "rf", "run_order", "operating_conditions"])].copy(); cc["model"] = cc.model.map(NM); cc = cc[["threshold_mm", "model", "chance_pr_auc_worn_share", "pr_auc", "pr_auc_minus_chance", "lo", "hi", "roc_auc_minus_0.5", "roc_lo", "roc_hi"]].sort_values(["threshold_mm", "model"]); T(cc.round(3), 3)
    B("RF and run order are clearly above chance at every threshold. IF and EIF are above chance at every threshold. RRCF is above chance at 0.3 mm (PR-AUC +0.15, interval 0.07 to 0.29) and 0.4 mm, but at 0.2 mm its interval includes 0 (-0.04 to 0.18) for both PR-AUC and ROC-AUC, so it is not established there.")
    B("Operating conditions alone (depth of cut, feed, material) are at chance at all thresholds, as expected.")
    B(f"RF vs run order at 0.3 mm: +{d.pr_auc_diff:.2f} PR-AUC, interval {d.pr_lo:.2f} to {d.pr_hi:.2f}, borderline. ROC-AUC difference interval {d.roc_lo:.2f} to {d.roc_hi:.2f} includes 0. Not established at 0.2 and 0.4 mm.")
    H("5.2 Inside each case", 2); F("nasa_per_case_roc.png", 5.2)
    P_("Run order has ROC-AUC 1.0 inside every case, because wear never decreases as a tool is used. Its pooled score is weaker only because cases reach wear after different numbers of runs. RF also ranks runs well inside most cases (0.75-1.00). The detectors vary a lot between cases (from 0.00 to 1.00), which shows how unstable they are with only 16 cases and few healthy examples per fold. Per-case values rest on a handful of runs each and must not be over-read.")
    H("5.3 Score against measured wear", 2); F("nasa_scores_vs_wear.png", 6.8)
    H("5.4 Pooling caveat", 2)
    P_("All headline metrics pool the held-out scores of 16 different fold models. For RF (a probability) this is reasonable. For IF, EIF and RRCF the raw anomaly scores come from detectors fitted on different healthy sets and scalers, so their scales are not guaranteed to match across folds, which could lower the pooled ROC-AUC/PR-AUC. I checked this using only the saved scores: the table compares pooled ROC-AUC with the ROC-AUC computed inside each case (cases having both classes).")
    T(PK[PK.threshold_mm == 0.3].assign(model=lambda d: d.model.map(NM)).round(3), 3)
    P_("The evidence is mixed, so no firm claim is made. For the detectors the per-case MEDIAN is 0.05-0.08 higher than the pooled value, but the per-case MEAN (0.71-0.73) is essentially the same as the pooled value (0.70-0.71), and each per-case value rests on a few runs. A scale mismatch cannot be ruled out, and it cannot be shown either. What can be said: the detectors are weak and unstable on this data both pooled and per case. For RF and run order the per-case values are higher than pooled because pooling mixes cases that reach wear after different numbers of runs, not because of scale. No pooled metric was altered or replaced, and no new normalisation was introduced, because that would be a new analysis.")
    H("6. Threshold sensitivity (0.2 / 0.3 / 0.4 mm)")
    s = M[["threshold_mm", "model", "prevalence", "pr_auc", "roc_auc", "f1"]].copy(); s["model"] = s.model.map(NM); T(s.sort_values(["model", "threshold_mm"]), 3); F("nasa_threshold_sensitivity.png", 6.6)
    P_("The ranking of the point estimates is stable: RF >= run order > IF ~ EIF ~ RRCF > chance at every threshold, with operating conditions at chance (only some of these gaps are statistically established, see 5.1; RRCF is not established above chance at 0.2 mm). The detectors' ROC-AUC stays near 0.62-0.72 whatever the threshold. PR-AUC values move mostly because the chance level changes with the share of worn runs (0.658, 0.479, 0.356), so PR-AUC must be compared with that level, not across thresholds. The 'train-prevalence (artifact)' rows are shown for completeness only (section 5.0). The definition of 'worn' therefore changes the numbers but not the conclusions.")
    H("6.1 Per material", 2)
    pm = M[M.threshold_mm == 0.3][["model", "pr_auc_material_1", "pr_auc_material_2"]].copy(); pm["model"] = pm.model.map(NM); T(pm.rename(columns={"pr_auc_material_1": "PR-AUC cast iron", "pr_auc_material_2": "PR-AUC steel"}), 3)
    P_("Performance is pooled across materials in training; per-material figures are descriptive only (each has 8 cases or fewer) and are not separate experiments.")
    H("7. Interpretation and adaptability of the model types")
    B("RF (supervised): adapts well. Given labelled wear, it uses the sensor features effectively on unseen tools. Its limit is that it needs wear labels (measured VB), which cost effort in practice, and that the evidence for 'more than run order' is weak.")
    B("IF, EIF, RRCF (healthy-only): adapt poorly here. Reasons consistent with the evidence, not proven: only about 36 healthy runs exist overall (fewer per fold), 78 features of mixed relevance, and wear in these signals is gradual and depends on material and cutting conditions, so 'unusual' is not the same as 'worn'. They were not tuned, because the agreed protocol forbids tuning to get better results.")
    B("IF vs EIF vs RRCF: no difference could be shown. The extra flexibility of EIF/RRCF gives no demonstrated benefit on this data.")
    B("This is consistent with the AI4I TWF finding that detectors are weak where wear drives failure, but the two datasets are unrelated and this experiment does not validate or improve anything on AI4I.")
    H("8. Limitations and possible sources of error")
    for t in ["Only 16 cases (2 materials, 8 operating-condition combinations); intervals are wide and case-level bootstrap with 16 cases is itself approximate.",
              "The 'worn' label is my definition from VB, not a dataset label; VB was measured irregularly and 21 runs are unmeasured, so those runs are excluded from evaluation. VB = 0.00 entries may be nominal.",
              "Evaluation is on runs with measured VB only (146 of 166 valid runs), which may differ from the unmeasured ones.",
              "Healthy-only fitting leaves very few healthy runs per fold; cases 15 and 16 have none.",
              "Pooled metrics mix scores from 16 fold models; for the unsupervised detectors a scale mismatch between folds could lower pooled values (not shown either way, section 5.4).",
              "The 'prevalence' baseline is an artifact of leave-one-case-out and is not the chance level (section 5.0); the first version of this report mislabelled it as guessing.",
              "Metrics are pooled over cases; thresholds from a different case mix may not transfer. No settings were tuned, so detector results may understate what tuning could do, but tuning on 16 cases would risk overfitting.",
              "Run order is a very strong baseline within a case; in a real shop floor the number of runs may be unknown or irrelevant, so this is a benchmark of information, not a deployable rule.",
              "Features are generic statistics; richer signal processing might help and was not tried (not approved).",
              "The 250 Hz sampling rate and units are from the dataset description and could not be checked from the file.",
              "No remaining-useful-life prediction, no time-series forecasting, no real-time monitoring, no deployment, no industrial validation."]: B(t)
    H("9. Conclusions supported by the evidence")
    B("The data matches the documented structure except for one run (case 12, run 1, 15,360 samples), which was excluded with approval and could not have affected any fit or metric.")
    B("A supervised RF on simple signal statistics identifies worn tool runs on unseen cases far better than guessing and better than the healthy-only detectors.")
    B("The healthy-only detectors give only modest above-chance ranking (RRCF not established above chance at 0.2 mm) and are not adequate as a wear alarm in this setup.")
    B("Whether the sensors add value beyond knowing how long the tool has been used is not established by this data.")
    B("Conclusions hold for the three thresholds tested; they do not extend to other machines, tools, materials or to industry.")
    H("10. Tests, integrity and reproduction")
    P_(f"DEV-only test run (feature, Phase 1, Phase 2, protocol, Phase 3 TWF and Phase 3 NASA test files; the pipeline and the dashboard were not re-run, and no AI4I locked-set file was read): {tests}")
    P_("Reading the test result: after the approved local git checkpoint, 3 integrity tests (one each in test_stage6_phase2, test_stage6_protocol and test_stage6_phase3_twf) fail, and only because they compare against historical manifests that also list 5 bookkeeping files inside the .git folder (index, info/exclude, logs, branch reference). Those files legitimately changed when the checkpoint commit was made. The same check run on every non-.git protected file reports 0 changed and 0 missing (next paragraph). Before the checkpoint the same tests passed (61 passed). The integrity code and tests were NOT edited to make them pass; making them ignore .git is on the deferred polish list. The other 58 tests pass.")
    P_(f"Integrity manifest before_phase3 (original project + Phase 1 + Phase 2), checked after the correction: {ver.get('protected_files', '?')} protected files; changed (excluding the .git folder): {len(ver.get('changed_non_git', []))}; missing: {len(ver.get('missing_non_git', []))}. The .git folder is listed in that historical manifest, so the local git checkpoint legitimately changes {len(ver.get('changed_git', []))} .git files; that is expected and the manifest files themselves were not edited.")
    P_("Tests excluded on purpose: 37 older test functions (Stage 3-5 pipeline, dashboard, SHAP, leakage and protocol tests) depend on fixtures that run the original pipeline, which reads the locked AI4I test set. The locked set was already read twice and the Stage 6 rule forbids reading it again, so these tests were deliberately not re-run. Their last successful run was in Stage 5 / Phase 1 and their inputs (source files, configs, outputs) have since been verified unchanged by the file-hash manifest instead. They were not re-run after the correction either.")
    P_("Reproduce (from the project folder, with stage6/data/nasa_milling/mill.zip in place): python -m stage6.phase3.nasa.data ; python -m stage6.phase3.nasa.experiments ; python -m stage6.phase3.nasa.analysis ; python -m stage6.phase3.nasa.analysis corrections ; python -m stage6.phase3.nasa.report. Seeds are fixed (42); the full run takes roughly 30-40 minutes on 2 CPU cores.")
    doc.save(str(D.ROOT / "PulseForge_Stage6_Phase3_NASA_Milling_Report.docx"))

if __name__ == "__main__": build()
