"""Builds the Phase 2 report (DOCX) from Stage 6 DEV result CSVs."""
import json, pandas as pd
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt
R = Path("stage6/results/phase2"); F = Path("stage6/figures/phase2"); I = Path("stage6/results/integrity")
doc = Document(); doc.styles["Normal"].font.size = Pt(10.5)
H = lambda t, l=1: doc.add_heading(t, l); P = lambda t: doc.add_paragraph(t); B = lambda t: doc.add_paragraph(t, style="List Bullet")
def T(df, fmt=3):
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Light Grid Accent 1"
    for i, c in enumerate(df.columns): t.rows[0].cells[i].text = str(c)
    for r in df.itertuples(index=False):
        cells = t.add_row().cells
        for i, v in enumerate(r): cells[i].text = "" if pd.isna(v) else (f"{v:.{fmt}f}" if isinstance(v, float) else str(v))
    doc.add_paragraph()
def IMG(n, w=6.0): doc.add_picture(str(F / n), width=Inches(w))
csv = lambda n: pd.read_csv(R / n)

doc.add_heading("PulseForge Stage 6, Phase 2 Report", 0)
P("Explainable AI and robustness testing of the four existing AI4I models. Author: Vivek Ranjan Upadhyay. All results use the 7,000-row DEV split only. The locked test set was not read, "
  "and run_pipeline.py was not re-run (it reads the locked set). These are controlled offline experiments, not real-time or industrial validation. Explanations describe what the models use; they do not prove what causes a failure.")

H("1. Summary in simple words")
rk = csv("robustness_ranking.csv").set_index("model"); C = csv("robustness_common_scenarios.csv"); ab = C.groupby("model").pr_auc.mean()
B("RF explanations (TreeSHAP, additive, probability units): the model relies on Power and Strain most, then TempDiff and RotSpeed; ToolWear is least. For each documented failure type the top driver is the input that carries the rule in 82% to 99% of failure rows (chance is 20% to 40%).")
B("IF and EIF: occlusion sensitivity points to the rule-defining sensors in 78% to 99% of failure rows. RRCF does so for heat (93%), overstrain and tool wear but is near chance for power failures (54% vs 50%). These are sensitivities, not additive explanations.")
B("TreeSHAP for Isolation Forest was verified and then NOT used as an explanation: it adds up exactly on the average path-length scale but not on the anomaly-score scale (the score is a non-linear transform of path length).")
B(f"Robustness (13 scenarios every model ran, folds 0 to 2): share of clean PR-AUC kept: EIF {rk.loc['eif','mean_pr_auc_retained']:.2f}, IF {rk.loc['if','mean_pr_auc_retained']:.2f}, RRCF {rk.loc['rrcf','mean_pr_auc_retained']:.2f}, RF {rk.loc['rf','mean_pr_auc_retained']:.2f}. "
  f"RF starts much higher (clean {rk.loc['rf','clean_pr_auc']:.2f}) but loses the most in relative terms; in absolute PR-AUC averaged over the corrupted scenarios the models end up close: EIF {ab['eif']:.2f}, RF {ab['rf']:.2f}, IF {ab['if']:.2f}, RRCF {ab['rrcf']:.2f}.")
B("Noise at one full sensor SD is damaging for every model (PR-AUC of every model falls to 0.06 to 0.17). Even 0.25 SD noise cuts RF PR-AUC from 0.86 to 0.39. RF is very sensitive to a biased or missing Torque or RotSpeed. A missing ToolWear or biased ToolWear hurts RF little, because it barely uses that input.")
B("Training-coverage shift (train only on low-wear rows, test on high-wear rows): RF PR-AUC falls by 0.29, RRCF by 0.26, IF by 0.13; EIF did not fall (+0.03, no evidence of harm).")
B("Nothing in the models, configs, features or thresholds was changed. These are findings about the existing models, not improvements.")

H("2. Common setup")
P("Models: the frozen Stage 5 configurations (IF, RRCF, RF on F8; EIF on F7). The same 5 outer DEV folds as Phase 1 were used; RRCF was run on the first 3 folds only because its scoring is slow (about 21 minutes per fold for the robustness run). "
  "Every clean score in the robustness run was checked against the cached Phase 1 score before use (identical for IF, EIF and RF; RRCF clean blocks identical too because they are scored first in the same order).")

H("3. Part 1: Explainable AI")
H("3.1 Audit of the existing RF SHAP analysis", 2)
P("The existing explain_with_shap code is correct (TreeExplainer, failure class, probability units, additivity checked). Weaknesses: it was computed on locked rows, so it could not be reused; it averages over all rows, which are 97% normal; it has no failure-type split, no per-row reasons, no stability check, no comparison with other importance measures and no treatment of correlated inputs. The existing outputs/ files were left untouched. The analysis was repeated on DEV rows, out of fold (each row explained by a forest that never saw it).")
H("3.2 Random Forest results (additive SHAP, probability units)", 2)
imp = csv("xai_rf_importance.csv"); T(imp[["feature", "mean_abs_shap_failures", "mean_abs_shap_normal", "mean_abs_shap_HDF", "mean_abs_shap_PWF", "mean_abs_shap_OSF", "mean_abs_shap_TWF", "impurity_importance_mean_over_folds", "perm_importance_pr_auc_drop"]])
IMG("xai_rf_importance.png", 5.2); IMG("xai_rf_by_type.png", 4.6)
ra = csv("xai_rf_rule_agreement.csv"); T(ra[["failure_type", "n", "defining_inputs", "top1_is_defining_input", "chance_level"]])
P("Failure types are explained by the inputs that carry the documented AI4I rule: HDF by TempDiff, PWF by Power, OSF by Strain, TWF by ToolWear. The RNF row is shown for completeness: RNF is random by construction and most RNF rows are labelled non-failure, so no rule agreement is expected or claimed.")
st = csv("xai_rf_stability.csv"); T(st)
P("Stability: the ranking by seed is identical, but across folds the agreement is only moderate (mean Kendall tau 0.6, minimum 0.2) because TempDiff and RotSpeed are near ties. Treat their relative order as unreliable.")
iv = csv("xai_rf_path_vs_interventional.csv"); T(iv)
P("Correlated inputs: Strain and ToolWear are strongly rank-correlated (see xai_feature_correlation.csv), so permutation importance gives Strain a low value (0.16) while SHAP ranks it second. The default SHAP (tree-path-dependent) and the interventional variant give almost the same average sizes, but agree on the single top feature for only 64% of rows (this subset includes 150 normal rows per fold whose SHAP values are tiny). Conclusion: the global ranking of Power and Strain above ToolWear is stable, per-row top-1 attribution is less certain, and none of this says which input causes a failure.")

H("3.3 Detectors: occlusion sensitivity (not additive)", 2)
P("Method. For a row and a sensor, sensitivity = score(row) minus the average score of the row after that sensor is replaced by values from 10 random normal training rows (5 for RRCF). Positive means the row's own value makes it look more anomalous than a typical normal value. "
  "Derived features are recomputed after the replacement. The two temperature sensors are replaced together, because replacing only one creates an impossible TempDiff (the first version did this and under-reported heat failures; the joint version is the one reported). "
  "These numbers are sensitivities. They are not an additive decomposition: they do not sum to the anomaly score, the models use different score units, and they cannot be compared in size across models. Rows explained: all 237 DEV failures and 60 random normal rows per fold, each by a model that never saw it.")
ds = csv("xai_detectors_sensitivity_summary.csv"); T(ds[["model", "group", "n"] + [c for c in ds.columns if c.startswith("mean_gsens_")]])
IMG("xai_detectors_sensitivity.png", 6.5)
da = csv("xai_detectors_rule_agreement.csv"); T(da.iloc[:, :6]); IMG("xai_rule_agreement.png", 5.6)
P("Normal rows show negative sensitivity for RotSpeed and Torque (strongest for RRCF). Replacing one of these two with a random normal value breaks their strong inverse relationship, which produces an unusual combination and a higher score. This is a known weakness of occlusion with correlated inputs. So compare failure groups with the normal row, not with zero.")
T(csv("xai_detectors_stability.csv")); T(csv("xai_detectors_agreement.csv")); T(csv("xai_detectors_scoring_noise.csv"))
P("Reliability of these explanations: changing the random reference rows changes the sensitivities moderately (Spearman 0.71 for IF, 0.78 for EIF; the top-1 sensor group agrees for about 67% to 68% of rows). IF and EIF agree with each other on the top group for 87% of failure rows; RRCF agrees with them less (69% to 73%). "
  "RRCF scoring itself is noisy: re-scoring the same rows gives a score difference with SD about 0.08, against average absolute sensitivities of 0.3 to 0.5, and Spearman only about 0.83 between two scorings of the whole test fold (rrcf_scoring_repeatability.csv). Small RRCF sensitivities (below roughly 0.1) are within noise.")
H("3.4 TreeSHAP check for Isolation Forest", 2)
tv = json.loads((R / "xai_if_treeshap_verification.json").read_text())
T(pd.DataFrame([{"quantity": k, "value": v} for k, v in tv.items() if k not in ("verdict",)]), fmt=6); P(tv["verdict"])
tc = json.loads((R / "xai_if_treeshap_vs_occlusion.json").read_text())
P(f"Diagnostic only (depth scale, not used as an explanation of the score): on the {tc['failure_rows']} failure rows of fold 0 the top feature of -TreeSHAP agrees with the top model-input occlusion feature in {tc['top1_feature_agreement']:.0%} of rows, and the mean per-row Spearman correlation across features is {tc['mean_per_row_spearman_between_features']:.2f}. EIF (oblique splits) and RRCF have no applicable tree-attribution method and none was forced onto them.")
H("3.5 Individual records", 2)
cs = csv("xai_cases.csv"); T(cs[["failure_type", "case", "row_index", "Type", "rf_probability", "rf_flag", "rf_top_shap_inputs", "if_top_sensitivity_groups", "eif_top_sensitivity_groups", "rrcf_top_sensitivity_groups"]])
P("Cases were chosen by a fixed rule (lowest row index per type among true positives and among RF misses, plus the three highest-probability normal rows), not by how nice they look. Observations: for RF true positives the SHAP inputs match the failure type (e.g. TempDiff and RotSpeed for HDF, Power for PWF). For misses the picture varies: row 77 (a TWF, RF probability 0.01) shows weak signals in every model, which is what a hard-to-detect failure looks like, while row 5400 (an OSF, RF probability 0.41, just under its threshold) is still pointed at by Strain in RF and by ToolWear in all three detectors. For the highest-probability normal rows, ToolWear drives the RF score, so RF false alarms are mainly high-wear healthy rows. The per-row detector sensitivities are often small, so single-row detector explanations should be read cautiously.")

H("4. Part 2: Robustness testing")
H("4.1 Method", 2)
P("Models are fitted on clean training rows. Only the outer-test rows are corrupted, in memory, as new copies; the original dataset and the DEV table are never modified (tested). Corruption is applied to the five raw sensors and the derived features are recomputed. "
  "Noise sizes and the imputation value come from the clean training normal rows of each fold. Missing values are filled with the training-normal median (a single, simple imputation: an assumption, not a recommendation). Only physical lower bounds (0) are enforced. Every random scenario has a fixed seed; manifest hashes are in robustness_manifest.csv, and one example corrupted copy per family is in stage6/results/phase2/perturbed_examples. "
  "Thresholds are the Phase 1 max-F1 thresholds from clean inner out-of-fold scores, so the corrupted data is judged at the operating point the model really had. PR-AUC and ROC-AUC do not depend on thresholds.")
T(pd.DataFrame([["noise", "Gaussian, SD = 0.1, 0.25, 0.5, 1.0 x each sensor's normal SD, all 5 sensors", "5 seeds (RRCF: 0.25 and 1.0, 3 seeds)"],
                ["missing values", "1%, 5%, 10%, 20% of sensor values removed, median-filled", "5 seeds (RRCF: 5% and 20%, 3 seeds)"],
                ["missing sensor", "one sensor entirely replaced by its normal median (also equals a stuck sensor)", "5 sensors (RRCF: RotSpeed, Torque, ToolWear)"],
                ["bias", "+1 SD offset on one sensor", "5 sensors (RRCF: 3)"],
                ["gain", "one sensor reads 1.10 times its true value", "5 sensors (RRCF: 3)"],
                ["covariate shift", "test rows resampled with weights tilted toward high ToolWear (+1, +2), low RotSpeed (-1, -2), or Type H x5; 20 draws per fold", "uses clean scores, no refit"],
                ["training-coverage shift", "train only on rows below the median ToolWear, test on rows at or above it, versus the full-train model on the same rows", "threshold-free metrics only"]], columns=["family", "what was changed", "scope"]))
H("4.2 Model comparison (common folds 0-2, 13 scenarios every model ran)", 2)
T(rk.reset_index()[["model", "n_scenarios", "clean_pr_auc", "mean_pr_auc_retained", "median_pr_auc_retained", "worst_pr_auc_retained", "worst_scenario", "mean_roc_auc_retained", "mean_d_alerts_per_1000", "rank_by_mean_retained"]])
T(csv("robustness_family_common.csv"))
pv = C.pivot(index="scenario", columns="model", values="pr_auc").reset_index(); T(pv)
IMG("robust_noise_missing.png", 6.5); IMG("robust_alert_inflation.png", 6.5); IMG("robust_sensor_faults.png", 6.5)
P("Observations. (1) Relative to its own clean score, EIF and IF keep the most under noise and missing values; RF and RRCF lose the most. (2) Because RF starts from a much higher clean score, its absolute PR-AUC under many faults is still similar to EIF's, and it is better under missing or biased ToolWear and 5% missing values; it is clearly worse under RotSpeed or Torque faults (for example Torque bias: RF 0.17 vs EIF 0.50). "
  "(3) At the fixed clean threshold, RRCF produces the largest increase in alerts under noise and bias (hundreds per 1,000 rows), meaning its alarm rate is not stable when inputs drift, while RF's alert count changes least. (4) ROC-AUC is retained better than PR-AUC for all models (0.88 to 0.94 on average): rankings survive better than the top of the ranking. "
  "(5) The retained fraction favours models with a low starting point, so absolute values are shown too.")
H("4.3 Distribution shift", 2)
sa = csv("shift_covariate.csv"); T(sa[["model", "shift", "folds", "prevalence_shifted", "pr_auc", "roc_auc", "recall", "alerts_per_1000", "d_pr_auc", "d_roc_auc"]]); IMG("shift_covariate.png", 6.5)
P("PR-AUC depends on how common failures are, and tilting the test rows changes the failure rate (3% to 10%). A rise in PR-AUC under the low-speed tilt therefore partly reflects more failures, not a better model. ROC-AUC is the fairer comparison: RF changes by at most -0.04, IF and EIF by -0.05 at most, RRCF falls most (-0.10 under the strongest wear tilt). Shift results use clean scores resampled from the test rows; they do not test a genuinely new operating regime.")
tw = csv("shift_train_wear.csv"); T(tw[["model", "n_low_train", "failures_in_low_train", "n_test_high_wear", "failures_high_wear", "pr_auc_full_train", "pr_auc_low_wear_train", "d_pr_auc", "roc_auc_full_train", "roc_auc_low_wear_train", "d_roc_auc"]]); IMG("shift_train_wear.png", 5.2)
P("Training only on low-wear rows removes most wear-related failures from training, so a large drop for the supervised RF (and for RRCF) is expected. EIF is not harmed in this test (+0.03 PR-AUC; five folds, no significance claim). Read this as a training-coverage test, not a general statement about drift.")

H("5. Limitations, assumptions and things that did not work cleanly")
for t in ["Everything is DEV-only, 5 folds (RRCF 3 folds, reduced scenario list). Confidence intervals in robustness_summary.csv are t-intervals over 3 to 5 folds and are wide; no significance test is claimed for any model ranking.",
          "Corruptions are simple synthetic ones (independent noise, median fill, constant bias). Real sensor faults are correlated and time-dependent, which this static dataset cannot represent.",
          "RRCF scoring is position-dependent (random stream of the tree probe insertion): repeated scoring changes PR-AUC by up to 0.023 and Spearman is about 0.83. Its robustness numbers include this noise; effects much larger than 0.03 PR-AUC are real, small ones are not distinguishable.",
          "First occlusion version replaced single temperature sensors and misreported heat failures. The joint temperature occlusion replaced it before any conclusion was written. The earlier cache files (stage6/cache/phase2/occ_*.npz) are superseded by occ2_*.npz and are not used; I could not delete them in this environment, so please delete them if you wish.",
          "Occlusion sensitivities are not additive, depend on the reference rows (top-1 group agreement across two reference draws is about 67%) and are biased by correlated inputs (RotSpeed with Torque, temperatures with each other).",
          "RF explanations: ToolWear and Strain are strongly correlated, so their individual SHAP shares can shift between them; fold-to-fold ranking of TempDiff versus RotSpeed is unstable.",
          "Only 1 explained failure row has the RNF label (RNF rows are mostly labelled non-failure in AI4I); no conclusion is drawn about RNF.",
          "Rule agreement uses AI4I's documented generation rules; it shows the models respond to the sensors the data was built from, which is expected for synthetic data, and says nothing about real machines.",
          "Not run, for DEV-only reasons: run_pipeline.py and the test files that call it (they read the locked set). Pipeline and dashboard integrity therefore rest on file hashes, not on re-execution."]: B(t)

H("6. Tests executed")
P("Run in this phase (DEV-only): tests/test_stage5_features.py, test_stage6_phase1.py, test_stage6_phase2.py (18 tests: corruption never modifies inputs, reproducibility, exact noise/missing/bias/gain behaviour, derived features follow corrupted sensors, scenario registry, shift weights, original dataset hash, clean blocks equal Phase 1 scores, RF SHAP additivity, TreeSHAP verdict, occlusion formula on a toy scorer, integrity manifest) and test_stage6_protocol.py. Result: 41 passed, 0 failed, 0 skipped. "
  "Not run: the full 72-test suite, because its fixtures execute run_pipeline.py, which reads the locked set. The last full run (72 passed) was in Phase 1 before any Phase 2 file existed.")

H("7. Architecture integrity report")
v = json.loads((I / "verify_before_phase2.json").read_text())
P(f"A manifest of {v['protected_files']} files was taken before Phase 2 started. It covers the whole original project and all Phase 1 code, caches, results, figures and reports. Verification after Phase 2: changed files {len(v['changed'])}, missing files {len(v['missing'])}. "
  f"New files are all new Phase 2 outputs ({len(v['new_files'])} files). No Stage 5 config, feature, threshold, dashboard or historical result was modified; the AI4I dataset hash is unchanged (tested). Files outside stage6/ created: tests/test_stage6_phase2.py only.")
doc.save("PulseForge_Stage6_Phase2_Report.docx"); print("saved")
