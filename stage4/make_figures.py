"""Figures for the Stage 4 report, from saved results only (stage4/results, stage4/cache). Writes stage4/figures/*.png"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stage4 import engine, analysis as an
from stage4.final_analysis import load, labels

FIG = engine.ROOT / "stage4" / "figures"; FIG.mkdir(exist_ok=True)
R = engine.RESULTS; MODELS = ["if", "eif", "rrcf", "rf"]
NAME = {"if": "Isolation Forest", "eif": "Extended IF", "rrcf": "RRCF", "rf": "Random Forest"}
COL = {"baseline": "#8a8f98", "tuned": "#1f6fb2"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})

def pr_curves():
    z = np.load(R / "final_curves.npz"); main = pd.read_csv(R / "final_locked_main.csv")
    y_all, _ = labels(); rate = 102 / 3000
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for a, m in zip(ax, MODELS):
        for c in ("baseline", "tuned"):
            ap = main[(main.config == c) & (main.model == m)].pr_auc.iloc[0]
            a.plot(z[f"{c}_{m}_pr_recall"], z[f"{c}_{m}_pr_precision"], color=COL[c], lw=1.6, label=f"{c} (PR-AUC {ap:.3f})")
            r = main[(main.config == c) & (main.model == m)].iloc[0]; a.plot(r.recall, r.precision, "o", color=COL[c], ms=5)
        a.axhline(rate, color="k", lw=.7, ls=":"); a.set_title(NAME[m]); a.set_xlabel("Recall"); a.legend(fontsize=7, loc="upper right")
    ax[0].set_ylabel("Precision"); fig.suptitle("Precision-recall curves on the locked test rows (dots = chosen F1 operating point; dotted = failure rate 3.4%)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "pr_curves_locked.png", dpi=170); plt.close(fig)

def confusion():
    main = pd.read_csv(R / "final_locked_main.csv")
    fig, ax = plt.subplots(2, 4, figsize=(11, 5))
    for i, c in enumerate(("baseline", "tuned")):
        for j, m in enumerate(MODELS):
            r = main[(main.config == c) & (main.model == m)].iloc[0]; cm = np.array([[r.tn, r.fp], [r.fn, r.tp]], int)
            a = ax[i, j]; a.imshow(np.log1p(cm), cmap="Blues", vmin=0, vmax=9); a.grid(False)
            for (u, v), val in np.ndenumerate(cm): a.text(v, u, f"{val:,}", ha="center", va="center", color="white" if np.log1p(val) > 5 else "black", fontsize=10)
            a.set_xticks([0, 1], ["pred normal", "pred failure"]); a.set_yticks([0, 1], ["actual normal", "actual failure"])
            a.set_title(f"{NAME[m]} - {c}\nF1 {r.f1:.3f}", fontsize=8.5)
    fig.tight_layout(); fig.savefig(FIG / "confusion_matrices_locked.png", dpi=170); plt.close(fig)

def per_type():
    t = pd.read_csv(R / "final_locked_per_type.csv"); t = t[t.op == "max_f1"]
    types = ["TWF", "HDF", "PWF", "OSF", "RNF"]; n = t[t.model == "rf"].drop_duplicates("type").set_index("type").n
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.0), sharey=True)
    for a, m in zip(ax, MODELS):
        for k, c in enumerate(("baseline", "tuned")):
            d = t[(t.model == m) & (t.config == c)].set_index("type").loc[types]
            a.bar(np.arange(5) + (k - .5) * .38, d.recall, .38, color=COL[c], label=c)
            for x, (rec, hit) in enumerate(zip(d.recall, d.detected)): a.text(x + (k - .5) * .38, rec + .02, f"{hit}", ha="center", fontsize=7)
        a.set_xticks(range(5), [f"{x}\n(n={n[x]})" for x in types]); a.set_title(NAME[m]); a.set_ylim(0, 1.1)
    ax[0].set_ylabel("Recall (locked rows)"); ax[0].legend(fontsize=7)
    fig.suptitle("Failure-type recall at the F1 operating point (labels above bars = failures detected)", fontsize=9); fig.tight_layout()
    fig.savefig(FIG / "failure_type_recall_locked.png", dpi=170); plt.close(fig)

def tradeoff():
    o = pd.read_csv(R / "phase4_ops_tuned.csv"); o = o[o.attainable]
    g = o.groupby(["model", "op"])[["precision", "recall"]].mean().reset_index()
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2), sharex=True, sharey=True)
    for a, m in zip(ax, MODELS):
        d = g[g.model == m]
        a.plot(d.recall, d.precision, "o", color=COL["tuned"])
        for _, r in d.iterrows(): a.annotate(r.op.replace("threshold_", "thr "), (r.recall, r.precision), fontsize=6, xytext=(3, 3), textcoords="offset points")
        a.set_title(NAME[m]); a.set_xlabel("Recall")
    ax[0].set_ylabel("Precision"); fig.suptitle("Operating points chosen on training data only (tuned models; mean over development folds)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "operating_points_dev.png", dpi=170); plt.close(fig)

def calibration():
    y_all, _ = labels(); fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for a, c in zip(ax, ("baseline", "tuned")):
        oof, ls, di, li = load(c, "rf"); yd, yl = y_all[di], y_all[li]
        for name, fn, col in (("raw", lambda p: p, "#c0392b"), ("Platt", an.fit_calibrator("platt", oof, yd), "#1f6fb2"), ("isotonic", an.fit_calibrator("isotonic", oof, yd), "#2e8b57")):
            p = fn(ls); edges = np.unique(np.quantile(p, np.linspace(0, 1, 9))); idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, len(edges) - 2)
            xs = [p[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]; ys = [yl[idx == b].mean() for b in range(len(edges) - 1) if (idx == b).any()]
            a.plot(xs, ys, "o-", color=col, ms=4, lw=1.2, label=name)
        a.plot([0, 1], [0, 1], "k:", lw=.8); a.set_xscale("symlog", linthresh=.02); a.set_yscale("symlog", linthresh=.02)
        a.set_title(f"RF {c}: reliability on locked rows"); a.set_xlabel("mean predicted probability"); a.legend(fontsize=7)
    ax[0].set_ylabel("observed failure rate"); fig.tight_layout(); fig.savefig(FIG / "rf_calibration_locked.png", dpi=170); plt.close(fig)

def rrcf_sizes():
    d = pd.read_csv(R / "search_rrcf_matrix_folds0-4.csv"); d = d[(d.num_trees == 200)]
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    for (meas, agg), g in d[d.scaler == "standard"].groupby(["measure", "aggregation"]):
        if agg in ("mean", "mean_log", "p90"): g = g.sort_values("tree_size"); ax.plot(g.tree_size, g.pr_auc_mean, "o-", ms=3, label=f"{meas}, {agg}")
    ax.set_xscale("log", base=2); ax.set_xlabel("points per tree"); ax.set_ylabel("PR-AUC (5 dev folds)"); ax.legend(fontsize=7); ax.set_title("RRCF: tree size, measure and aggregation (200 trees)")
    fig.tight_layout(); fig.savefig(FIG / "rrcf_search.png", dpi=170); plt.close(fig)

if __name__ == "__main__":
    for f in (pr_curves, confusion, per_type, tradeoff, calibration, rrcf_sizes): f()
