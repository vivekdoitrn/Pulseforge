"""Phase 1 figures. Reads only Stage 6 DEV result CSVs."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
R = Path("stage6/results/phase1"); F = Path("stage6/figures/phase1"); F.mkdir(parents=True, exist_ok=True)
C = {"if": "#4C78A8", "eif": "#72B7B2", "rrcf": "#F58518", "rf": "#54A24B"}

def ensemble():
    d = pd.read_csv(R/"ensemble_summary.csv").sort_values("pr_auc_pooled")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(d["method"], d["pr_auc_pooled"], color=["#54A24B" if m == "RF" else "#9AA5B1" for m in d["method"]])
    ax.set_xlabel("Pooled PR-AUC (DEV outer-test, 5 folds)"); ax.set_title("Ensembles vs single models (RF in green)")
    fig.tight_layout(); fig.savefig(F/"ensemble_prauc.png", dpi=160); plt.close(fig)

def thresholds():
    d = pd.read_csv(R/"thresholds_rules.csv")
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, g in d.groupby("model"):
        ax.scatter(g["false_alarm_rate"], g["recall"], label=m.upper(), color=C[m], s=35)
    ax.set_xlabel("False-alarm rate"); ax.set_ylabel("Recall"); ax.legend(); ax.set_title("Threshold rules: recall vs false alarms (DEV)")
    fig.tight_layout(); fig.savefig(F/"threshold_tradeoff.png", dpi=160); plt.close(fig)
    p = pd.read_csv(R/"thresholds_pr_curves.csv")
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, g in p.groupby("model"): ax.plot(g["recall"], g["precision"], label=m.upper(), color=C[m])
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(); ax.set_title("Pooled PR curves (DEV outer-test)")
    fig.tight_layout(); fig.savefig(F/"pr_curves.png", dpi=160); plt.close(fig)

def types():
    d = pd.read_csv(R/"type_performance.csv")
    t = d.pivot(index="type", columns="model", values="pr_auc").loc[["L", "M", "H"], ["if", "eif", "rrcf", "rf"]]
    ax = t.plot.bar(figsize=(7, 4.5), color=[C[m] for m in t.columns], rot=0)
    ax.set_ylabel("PR-AUC"); ax.set_title("PR-AUC by product Type (H has only 14 failures)")
    plt.tight_layout(); plt.savefig(F/"type_prauc.png", dpi=160); plt.close()

def feats():
    rows = []
    for m in ["if", "eif", "rf", "rrcf"]:
        d = pd.read_csv(R/f"features_{m}.csv"); d = d[d["gain"].notna()]
        rows += [(m.upper(), r.candidate, r.gain) for r in d.itertuples()]
    d = pd.DataFrame(rows, columns=["model", "cand", "gain"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    lab = [f"{a}: {b}" for a, b in zip(d.model, d.cand)]
    ax.barh(lab, d.gain, color="#C0504D"); ax.axvline(0, color="k", lw=.8); ax.axvline(.01, color="g", ls="--", lw=.8)
    ax.set_xlabel("PR-AUC change vs frozen base (green line = +0.01 acceptance)"); ax.set_title("Candidate features: all below zero")
    fig.tight_layout(); fig.savefig(F/"feature_gains.png", dpi=160); plt.close(fig)

if __name__ == "__main__":
    ensemble(); thresholds(); types(); feats(); print("ok")
