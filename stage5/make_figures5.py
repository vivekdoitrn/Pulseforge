"""Stage 5 figures, all drawn from files in stage5/results/ and stage4/cache (locked-score caches) - no numbers typed by hand."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; R = ROOT / "stage5" / "results"; FIG = ROOT / "stage5" / "figures"; FIG.mkdir(exist_ok=True)
GRAY, BLUE, ORANGE, INK, MUTE = "#9c9c9c", "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTE, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTE, "ytick.color": MUTE,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True})
N = {"if": "IF", "eif": "EIF", "rrcf": "RRCF", "rf": "RF", "lof": "LOF", "ocsvm": "OCSVM"}
main = pd.read_csv(R / "final5_main.csv"); types = pd.read_csv(R / "final5_per_type.csv")

def fig_locked():
    ms = ["if", "eif", "rrcf", "rf"]; fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for a, metric, title in zip(ax, ["pr_auc", "f1"], ["PR-AUC (threshold-free)", "F1 at the DEV-chosen threshold"]):
        w = 0.26
        for i, (c, col, lab) in enumerate([("base", GRAY, "Stage 3 baseline"), ("s4", BLUE, "Stage 4 tuned"), ("s5", ORANGE, "Stage 5")]):
            v = [main[(main.config == c) & (main.model == m)][metric].iloc[0] for m in ms]
            b = a.bar(np.arange(4) + (i - 1) * w, v, w * 0.92, color=col, label=lab)
            for x, y in zip(np.arange(4) + (i - 1) * w, v): a.text(x, y + 0.012, f"{y:.2f}", ha="center", fontsize=7)
        a.set_xticks(range(4)); a.set_xticklabels([N[m] for m in ms]); a.set_ylim(0, 1.05); a.set_title(title, fontsize=10, loc="left")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left"); fig.suptitle("Locked test set (3,000 rows, 102 failures): same rows, same protocol", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "fig_locked_compare.png", dpi=200); plt.close(fig)

def fig_screen():
    sets = ["F0_original", "F1_dT", "F2_power", "F3_strain", "F4_dT_power", "F5_core3", "F6_core3_extra", "F7_core3_noabs", "F8_derived_only"]
    short = ["F0 raw", "F1 +dT", "F2 +P", "F3 +Str", "F4 dT,P", "F5 core3", "F6 +2", "F7 no abs T", "F8 derived"]
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.2), sharey=True)
    for a, m in zip(axs.ravel(), ["rf", "if", "eif", "rrcf", "lof", "ocsvm"]):
        rows = {}
        for l in open(R / f"screen_{m}.jsonl"):
            x = json.loads(l); p = x["params"]
            ok = x["note"].startswith("feature-set screen") if m != "rrcf" else x["note"].startswith("feature-set screen")
            if m in ("lof", "ocsvm"):   # the untuned defaults screened on all sets (ocsvm default screen used 5 folds)
                ok = x["note"].startswith("feature-set screen")
            if ok and x["fs"] in sets: rows[x["fs"]] = x["pr_auc_mean"]
        v = [rows.get(s, np.nan) for s in sets]; a.bar(range(9), v, color=[GRAY] + [BLUE] * 8, width=0.7)
        for i, y in enumerate(v): a.text(i, y + 0.01, f"{y:.2f}", ha="center", fontsize=6.5)
        a.set_title(N[m] + ("  (5 folds)" if m in ("rrcf", "ocsvm") else "  (15 folds)"), fontsize=9, loc="left"); a.set_xticks(range(9)); a.set_xticklabels(short, rotation=60, ha="right", fontsize=7)
    axs[0, 0].set_ylabel("DEV PR-AUC"); axs[1, 0].set_ylabel("DEV PR-AUC"); fig.tight_layout(); fig.savefig(FIG / "fig_feature_sets.png", dpi=200); plt.close(fig)

def fig_types():
    order = ["TWF", "HDF", "PWF", "OSF", "RNF"]; ms = ["rf", "rrcf", "eif", "if", "lof", "ocsvm"]; t = types[types.op == "max_f1"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for a, cfg, title in zip(ax, ["s4", "s5"], ["Stage 4 (raw sensors)", "Stage 5"]):
        M = np.full((len(ms), 5), np.nan)
        for i, m in enumerate(ms):
            for j, ty in enumerate(order):
                r = t[(t.config == cfg) & (t.model == m) & (t.type == ty)]
                if len(r): M[i, j] = r.recall.iloc[0]
        im = a.imshow(M, vmin=0, vmax=1, cmap="Blues", aspect="auto"); a.set_xticks(range(5)); a.set_xticklabels(order); a.set_yticks(range(len(ms))); a.set_yticklabels([N[m] for m in ms]); a.grid(False); a.set_title(title, fontsize=10, loc="left")
        for i in range(len(ms)):
            for j in range(5): a.text(j, i, "n/a" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if (not np.isnan(M[i, j]) and M[i, j] > 0.6) else INK)
    fig.suptitle("Share of each failure type flagged on the locked set (threshold from DEV only; n: TWF 13, HDF 42, PWF 23, OSF 27, RNF 6)", fontsize=9, x=0.01, ha="left"); fig.tight_layout(); fig.savefig(FIG / "fig_failure_types.png", dpi=200); plt.close(fig)

def fig_alarms():
    import sys; sys.path.insert(0, str(ROOT)); from stage4 import engine
    y_all = pd.read_csv(engine.DATASET_PATH)["Machine failure"].to_numpy(); fig, axs = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    for a, m in zip(axs, ["if", "eif", "rrcf", "rf"]):
        for cfg, f, col, lab in (("s4", f"final_tuned_{m}.npz", BLUE, "Stage 4"), ("s5", f"final5_{m}.npz", ORANGE, "Stage 5")):
            z = np.load(engine.CACHE / f); y = y_all[z["locked_row_index"]]; s = z["locked_score"]; o = np.argsort(-s, kind="stable"); tp = np.cumsum(y[o]); fp = np.cumsum(1 - y[o])
            a.plot(tp / y.sum(), fp, color=col, lw=1.6, label=lab)
        a.set_title(N[m], fontsize=10, loc="left"); a.set_xlabel("recall (share of failures found)"); a.set_xlim(0, 1)
    axs[0].set_ylabel("false alarms (normal rows flagged)"); axs[0].legend(frameon=False, fontsize=8); axs[0].set_ylim(0, 700)
    fig.suptitle("False alarms rise as recall rises (locked set; every alert level, no threshold chosen here)", fontsize=9, x=0.01, ha="left"); fig.tight_layout(); fig.savefig(FIG / "fig_false_alarms.png", dpi=200); plt.close(fig)

def fig_blocks():
    g = [json.loads(l) for l in open(R / "grouped_cv.jsonl")]; d = {(x["model"], x["fs"]): x for x in g}
    pairs = [("rf", "F0_original", "F8_derived_only"), ("if", "F0_original", "F8_derived_only"), ("eif", "F0_original", "F7_core3_noabs")]
    scr = {}
    for m in ("rf", "if", "eif"):
        for l in open(R / f"screen_{m}.jsonl"):
            x = json.loads(l)
            if x["note"].startswith("feature-set screen"): scr[(m, x["fs"])] = x["pr_auc_mean"]
    fig, ax = plt.subplots(figsize=(6.4, 3.3)); w = 0.2
    for k, (lab, col, fn) in enumerate([("raw sensors, random folds", GRAY, lambda m, a, b: scr[(m, a)]), ("raw sensors, whole-block held out", "#4b4b4b", lambda m, a, b: d[(m, a)]["pooled_pr_auc"]),
                                       ("Stage 5 features, random folds", "#9dc8f7", lambda m, a, b: scr[(m, b)]), ("Stage 5 features, whole-block held out", ORANGE, lambda m, a, b: d[(m, b)]["pooled_pr_auc"])]):
        v = [fn(m, a, b) for m, a, b in pairs]; ax.bar(np.arange(3) + (k - 1.5) * w, v, w * 0.92, color=col, label=lab)
        for x, y in zip(np.arange(3) + (k - 1.5) * w, v): ax.text(x, y + 0.01, f"{y:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["RF", "IF", "EIF"]); ax.set_ylabel("DEV PR-AUC"); ax.legend(frameon=False, fontsize=7, loc="upper right"); ax.set_ylim(0, 1.15)
    ax.set_title("Holding out whole 1,000-row blocks of the file order", fontsize=10, loc="left"); fig.tight_layout(); fig.savefig(FIG / "fig_block_cv.png", dpi=200); plt.close(fig)

def fig_roworder():
    b = pd.read_csv(R / "audit_row_blocks.csv"); fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    ax[0].bar(b.block, b.failures - b.hdf, color=BLUE, label="other failures"); ax[0].bar(b.block, b.hdf, bottom=b.failures - b.hdf, color=ORANGE, label="HDF failures")
    ax[0].set_xlabel("block of 500 rows (blocks 8-9 = rows 4,001-5,000)"); ax[0].set_ylabel("failures per block"); ax[0].legend(frameon=False, fontsize=7.5, loc="upper left"); ax[0].set_title("Failures by file position", fontsize=10, loc="left")
    ax[1].plot(b.block, b.air - 273.15, color=BLUE, lw=1.6, marker="o", ms=3); ax[1].set_ylabel("mean air temperature (C)"); ax[1].set_xlabel("block of 500 rows"); ax[1].set_title("Air temperature drifts along the file", fontsize=10, loc="left")
    ax[2].plot(b.block, b.dT, color=ORANGE, lw=1.6, marker="o", ms=3); ax[2].set_ylabel("mean process - air (K)"); ax[2].set_xlabel("block of 500 rows"); ax[2].set_title("Temperature difference dips where HDF peaks", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(FIG / "fig_row_order.png", dpi=200); plt.close(fig)

def fig_labels():
    ms = ["rf", "if", "eif", "rrcf"]; V = ["L0", "L1", "L2", "L3", "L4"]; fig, ax = plt.subplots(figsize=(6.6, 3.2)); w = 0.15; cols = [GRAY, "#84b9f3", "#519ced", "#1b64be", ORANGE]
    for k, v in enumerate(V):
        vals = [json.loads((R / f"label_study_{m}.json").read_text())["variants"][v]["A_original_labels"]["pr_auc"] for m in ms]
        ax.bar(np.arange(4) + (k - 2) * w, vals, w * 0.92, color=cols[k], label={"L0": "L0 original", "L1": "L1 fail OR any flag", "L2": "L2 drop RNF-flagged", "L3": "L3 drop all 27", "L4": "L4 only TWF/HDF/PWF/OSF"}[v])
    ax.set_xticks(range(4)); ax.set_xticklabels([N[m] for m in ms]); ax.set_ylabel("DEV PR-AUC vs ORIGINAL labels"); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    ax.set_title("Training on five label readings changes little", fontsize=10, loc="left"); fig.tight_layout(); fig.savefig(FIG / "fig_labels.png", dpi=200); plt.close(fig)

if __name__ == "__main__":
    fig_locked(); fig_screen(); fig_types(); fig_alarms(); fig_blocks(); fig_labels(); fig_roworder()
