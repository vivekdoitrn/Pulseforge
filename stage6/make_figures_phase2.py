"""Phase 2 figures. Reads only Stage 6 DEV result CSVs under stage6/results/phase2."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path("stage6/results/phase2"); F = Path("stage6/figures/phase2"); F.mkdir(parents=True, exist_ok=True)
C = {"if": "#4C78A8", "eif": "#72B7B2", "rrcf": "#F58518", "rf": "#54A24B"}; N = {"if": "IF", "eif": "EIF", "rrcf": "RRCF", "rf": "RF"}
def save(name): plt.tight_layout(); plt.savefig(F / name, dpi=160); plt.close()

def xai_rf():
    t = pd.read_csv(R / "xai_rf_importance.csv").set_index("feature"); n = t[["mean_abs_shap_failures", "impurity_importance_mean_over_folds", "perm_importance_pr_auc_drop"]]; n = n / n.sum()
    n.columns = ["mean |SHAP| (failure rows)", "impurity importance", "permutation importance"]; n.plot.bar(figsize=(7.5, 4.3), rot=0, color=["#54A24B", "#9AA5B1", "#4C78A8"]); plt.ylabel("share of total"); plt.title("RF: three importance measures (DEV, out-of-fold)"); save("xai_rf_importance.png")
    cols = ["mean_abs_shap_HDF", "mean_abs_shap_PWF", "mean_abs_shap_OSF", "mean_abs_shap_TWF"]; M = t[cols]; fig, ax = plt.subplots(figsize=(6, 3.8)); im = ax.imshow(M.to_numpy(), cmap="Greens", aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels([c[-3:] for c in cols]); ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index)
    for i in range(M.shape[0]):
        for j in range(4): ax.text(j, i, f"{M.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("RF mean |SHAP| by failure type (probability units)"); fig.colorbar(im); save("xai_rf_by_type.png")

def xai_det():
    S = pd.read_csv(R / "xai_detectors_sensitivity_summary.csv"); cols = [c for c in S.columns if c.startswith("mean_gsens_")]; ms = [m for m in ("if", "eif", "rrcf") if m in set(S.model)]
    fig, axs = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 3.6), squeeze=False)
    for ax, m in zip(axs[0], ms):
        g = S[(S.model == m) & S.group.isin(["HDF", "PWF", "OSF", "TWF", "normal"])].set_index("group")[cols]; ax.imshow(g.to_numpy(), cmap="RdBu_r", vmin=-np.abs(g.to_numpy()).max(), vmax=np.abs(g.to_numpy()).max(), aspect="auto")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.replace("mean_gsens_", "").replace("Temps(Air+Process)", "Temps") for c in cols], rotation=30); ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index); ax.set_title(f"{N[m]}: mean occlusion sensitivity")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]): ax.text(j, i, f"{g.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.suptitle("Occlusion sensitivity (red = own value raises the score vs a typical normal value). Not additive. Colour scale and units differ per model.", fontsize=8); save("xai_detectors_sensitivity.png")
    A = pd.read_csv(R / "xai_detectors_rule_agreement.csv"); B = pd.read_csv(R / "xai_rf_rule_agreement.csv"); rows = []
    for t in ["HDF", "PWF", "OSF", "TWF"]:
        r = {"type": t, "RF": float(B[B.failure_type == t].top1_is_defining_input.iloc[0])}
        for m in ms: r[N[m]] = float(A[(A.model == m) & (A.failure_type == t)].top1_group_is_defining.iloc[0])
        rows.append(r)
    D = pd.DataFrame(rows).set_index("type"); D.plot.bar(figsize=(7.5, 4), rot=0, color=[C[k.lower()] for k in D.columns]); plt.ylim(0, 1.05); plt.ylabel("top-1 driver is a rule-defining input/sensor"); plt.title("Do explanations point at the sensors the AI4I rule uses? (chance ~0.2-0.5)"); save("xai_rule_agreement.png")

def robust():
    S = pd.read_csv(R / "robustness_summary.csv"); fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, fam, xl in zip(axs, ["noise", "missing_random"], ["noise SD as a multiple of each sensor's normal SD", "fraction of sensor values missing (median-filled)"]):
        for m in ["if", "eif", "rrcf", "rf"]:
            g = S[(S.model == m) & (S.family == fam)].copy(); g["lv"] = g.scenario.str.split("_").str[-1].astype(float); g = g.sort_values("lv"); ax.errorbar(g.lv, g.pr_auc_retained, marker="o", color=C[m], label=N[m] + (" (3 folds)" if m == "rrcf" else ""))
        ax.axhline(1, color="k", lw=.6); ax.set_xlabel(xl); ax.set_ylabel("PR-AUC retained (corrupted / clean)"); ax.set_title(fam.replace("_", " ")); ax.legend(fontsize=8)
    save("robust_noise_missing.png")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, fam, xl in zip(axs, ["noise", "missing_random"], ["noise level", "missing fraction"]):
        for m in ["if", "eif", "rrcf", "rf"]:
            g = S[(S.model == m) & (S.family == fam)].copy(); g["lv"] = g.scenario.str.split("_").str[-1].astype(float); g = g.sort_values("lv"); ax.plot(g.lv, g.d_alerts_per_1000, marker="o", color=C[m], label=N[m])
        ax.axhline(0, color="k", lw=.6); ax.set_xlabel(xl); ax.set_ylabel("change in alerts per 1,000 rows at the clean threshold"); ax.legend(fontsize=8); ax.set_title(fam.replace("_", " "))
    save("robust_alert_inflation.png")
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8)); sens = ["RotSpeed", "Torque", "ToolWear"]
    for ax, fam, lab in zip(axs, ["missing_sensor", "bias", "gain"], ["sensor missing (median)", "bias +1 SD", "gain x1.10"]):
        M = pd.DataFrame({N[m]: [S[(S.model == m) & (S.family == fam) & S.scenario.str.contains(s)].pr_auc_retained.mean() for s in sens] for m in ["if", "eif", "rrcf", "rf"]}, index=sens)
        im = ax.imshow(M.T.to_numpy(), cmap="RdYlGn", vmin=0, vmax=1.1, aspect="auto"); ax.set_xticks(range(3)); ax.set_xticklabels(sens); ax.set_yticks(range(4)); ax.set_yticklabels(M.columns); ax.set_title(lab)
        for i in range(4):
            for j in range(3): ax.text(j, i, f"{M.T.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.suptitle("PR-AUC retained (corrupted / clean) per sensor fault", fontsize=9); save("robust_sensor_faults.png")
    A = pd.read_csv(R / "shift_covariate.csv"); fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axs, ["d_pr_auc", "d_roc_auc"]):
        P = A.pivot(index="shift", columns="model", values=col)[["if", "eif", "rrcf", "rf"]]; P.columns = [N[c] for c in P.columns]; P.plot.bar(ax=ax, rot=30, color=[C[c.lower()] for c in P.columns]); ax.axhline(0, color="k", lw=.6); ax.set_title(col.replace("d_", "change in ").replace("_", "-").upper() + " under covariate shift")
    save("shift_covariate.png")
    B = pd.read_csv(R / "shift_train_wear.csv").set_index("model").loc[["if", "eif", "rrcf", "rf"]]; x = np.arange(4); fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(x - .2, B.pr_auc_full_train, .4, label="trained on all wear levels", color="#9AA5B1"); ax.bar(x + .2, B.pr_auc_low_wear_train, .4, label="trained on low-wear rows only", color="#C0504D")
    ax.set_xticks(x); ax.set_xticklabels([N[m] for m in B.index]); ax.set_ylabel("PR-AUC on high-wear test rows"); ax.legend(); ax.set_title("Training-coverage shift (ToolWear)"); save("shift_train_wear.png")

if __name__ == "__main__":
    xai_rf(); xai_det(); robust(); print("ok")
