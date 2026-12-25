"""Stage 3 Part 2/3: evaluate the saved baseline outputs. Trains NOTHING. Reads saved predictions + raw CSV.
Failure-type columns are used here only to describe which failures a model caught (evaluation, not training)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score,
                             average_precision_score, confusion_matrix)
ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "stage3" / "baseline_outputs"; OUT = ROOT / "stage3" / "analysis"; OUT.mkdir(exist_ok=True)
raw = pd.read_csv(ROOT / "dataset" / "dataset_ai4.csv")
cons = pd.read_csv(BASE / "consolidated_results.csv")
test = cons[cons["split"] == "test"].reset_index(drop=True)
types = ["TWF", "HDF", "PWF", "OSF", "RNF"]
test = test.merge(raw[["UDI"] + types + ["Type"]], on="UDI", validate="one_to_one")
y = test["actual_failure"].to_numpy()
M = {"if": ("Isolation Forest", "if_score", "if_prediction"), "eif": ("Extended Isolation Forest", "eif_score", "eif_prediction"),
     "rrcf": ("Robust Random Cut Forest", "rrcf_score", "rrcf_prediction"), "rf": ("Random Forest", "rf_probability", "rf_prediction")}
rng = np.random.default_rng(0)
boot_idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]

def prf(yt, p):
    tp = int(((p == 1) & (yt == 1)).sum()); fp = int(((p == 1) & (yt == 0)).sum()); fn = int(((p == 0) & (yt == 1)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)

rows, dist, pertype, saved_check = [], {}, [], {}
for k, (name, sc, pr) in M.items():
    assert test[sc].notna().all() and test[pr].notna().all(), f"{k}: missing predictions"
    s = test[sc].to_numpy(); p = test[pr].astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    precision, recall, f1 = prf(y, p)
    K = int(y.sum()); topk = np.argsort(-s, kind="stable")[:K]; top5 = np.argsort(-s, kind="stable")[: int(0.05 * len(y))]
    ci = {m: np.percentile([prf(y[i], p[i])[j] for i in boot_idx], [2.5, 97.5]).round(3).tolist() for j, m in enumerate(["precision", "recall", "f1"])}
    rows.append({"model_key": k, "model": name, "task": "classification" if k == "rf" else "anomaly detection",
        "accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p), "precision": precision, "recall": recall,
        "f1": f1, "specificity": tn / (tn + fp), "false_positive_rate": fp / (fp + tn), "mcc": matthews_corrcoef(y, p),
        "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "flagged": int(p.sum()), "false_alarms_per_true_catch": fp / tp if tp else float("nan"),
        "precision_at_K_(K=102)": float(y[topk].mean()), "recall_in_top_5pct": float(y[top5].sum() / y.sum()),
        "precision_ci95": ci["precision"], "recall_ci95": ci["recall"], "f1_ci95": ci["f1"]})
    q = [5, 25, 50, 75, 95, 99]
    dist[k] = {"normal_quantiles": dict(zip(q, np.percentile(s[y == 0], q).round(4))), "failure_quantiles": dict(zip(q, np.percentile(s[y == 1], q).round(4))),
               "normal_mean": float(s[y == 0].mean()), "failure_mean": float(s[y == 1].mean()),
               "threshold": json.loads((BASE / f"{k}_metrics.json").read_text())["threshold"]["value"],
               "pct_failures_above_normal_median": float((s[y == 1] > np.median(s[y == 0])).mean() * 100),
               "pct_failures_above_normal_p95": float((s[y == 1] > np.percentile(s[y == 0], 95)).mean() * 100),
               "n_unique_scores": int(len(np.unique(s)))}
    for t in types + ["any failure"]:
        m = (test["actual_failure"] == 1) if t == "any failure" else (test[t] == 1)
        n = int(m.sum()); c = int((p[m.to_numpy()] == 1).sum()) if n else 0
        pertype.append({"model_key": k, "failure_type": t, "n_in_test": n, "caught": c, "recall": c / n if n else None})
    j = json.loads((BASE / f"{k}_metrics.json").read_text())
    saved_check[k] = {"json_tp_fp_fn_tn": [j["test_metrics"][a] for a in ("tp", "fp", "fn", "tn")], "recomputed": [int(tp), int(fp), int(fn), int(tn)],
                      "json_roc_auc": j["test_metrics"]["roc_auc"], "recomputed_roc_auc": float(roc_auc_score(y, s)),
                      "cv_selection_f1_optimistic": j["threshold"]["selection_metrics_optimistic"]["f1"], "test_f1": f1}
    saved_check[k]["match"] = saved_check[k]["json_tp_fp_fn_tn"] == saved_check[k]["recomputed"] and abs(saved_check[k]["json_roc_auc"] - saved_check[k]["recomputed_roc_auc"]) < 1e-12

# majority-class baseline and test composition
base = {"test_rows": int(len(y)), "test_failures": int(y.sum()), "majority_class_accuracy": float((y == 0).mean()), "random_flag_precision": float(y.mean()),
        "test_type_counts": {t: int((test[t] == 1).sum()) for t in types}, "test_failures_with_no_type_flag": int(((y == 1) & (test[types].sum(axis=1) == 0)).sum())}
# reference ceiling from documented rules (diagnostic only, not a trained model; uses Type)
d = test.merge(raw[["UDI", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]], on="UDI")
pw = d["Torque [Nm]"] * d["Rotational speed [rpm]"] * 2 * np.pi / 60
rule = ((d["Process temperature [K]"] - d["Air temperature [K]"] < 8.6) & (d["Rotational speed [rpm]"] < 1380)) | (pw < 3500) | (pw > 9000) | (d["Tool wear [min]"] * d["Torque [Nm]"] > d["Type"].map({"L": 11000, "M": 12000, "H": 13000}))
rp, rr_, rf1 = prf(y, rule.astype(int).to_numpy()); base["documented_rule_reference_on_test"] = {"precision": rp, "recall": rr_, "f1": rf1, "flagged": int(rule.sum())}
# overlap between flagged sets (descriptive only; NOT a combined prediction)
fl = {k: set(test.index[test[M[k][2]] == 1]) for k in M}; fa = {k: fl[k] & set(test.index[y == 1]) for k in M}
anyfail = set(test.index[y == 1])
overlap = {"failures_caught_by_IF": len(fa["if"]), "by_EIF": len(fa["eif"]), "by_RRCF": len(fa["rrcf"]), "by_RF": len(fa["rf"]),
           "failures_caught_by_at_least_one_anomaly_detector": len(fa["if"] | fa["eif"] | fa["rrcf"]),
           "failures_caught_by_none_of_the_three_anomaly_detectors": len(anyfail - (fa["if"] | fa["eif"] | fa["rrcf"])),
           "failures_caught_by_RF_only": len(fa["rf"] - (fa["if"] | fa["eif"] | fa["rrcf"])),
           "failures_missed_by_all_four": len(anyfail - fa["if"] - fa["eif"] - fa["rrcf"] - fa["rf"]),
           "flagged_by_all_three_anomaly_detectors": len(fl["if"] & fl["eif"] & fl["rrcf"]),
           "pairwise_flag_overlap": {f"{a}&{b}": len(fl[a] & fl[b]) for a in M for b in M if a < b}}
# RF extra reference
rfj = json.loads((BASE / "rf_metrics.json").read_text())
base["rf_threshold_0.5_reference"] = rfj["test_metrics_at_threshold_0.5"]; base["rf_mean_test_probability"] = rfj["mean_test_probability"]
tab = pd.DataFrame(rows); tab.to_csv(OUT / "baseline_comparison.csv", index=False)
pd.DataFrame(pertype).to_csv(OUT / "per_failure_type_recall.csv", index=False)
(OUT / "baseline_analysis.json").write_text(json.dumps({"base": base, "distributions": dist, "overlap": overlap, "consistency_check": saved_check}, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

# figures
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
for a, (k, (name, sc, pr)) in zip(ax.ravel(), M.items()):
    s = test[sc].to_numpy(); bins = np.linspace(s.min(), s.max(), 50)
    a.hist(s[y == 0], bins=bins, alpha=.6, label=f"normal (n={int((y==0).sum())})", color="#4c78a8"); a.hist(s[y == 1], bins=bins, alpha=.7, label=f"failure (n={int(y.sum())})", color="#e45756")
    a.axvline(dist[k]["threshold"], color="k", ls="--", lw=1, label="threshold"); a.set_yscale("log"); a.set_title(name); a.set_xlabel("score (higher = more anomalous / more failure-like)"); a.set_ylabel("test rows (log)"); a.legend(fontsize=7)
fig.suptitle("Score distributions on the 3,000 untouched test rows"); fig.tight_layout(); fig.savefig(OUT / "score_distributions.png", dpi=150); plt.close(fig)
pt = pd.DataFrame(pertype); piv = pt.pivot(index="failure_type", columns="model_key", values="recall").reindex(types + ["any failure"])[list(M)]
fig, a = plt.subplots(figsize=(9, 4.5)); piv.plot.bar(ax=a); a.set_ylabel("recall on test rows"); a.set_xlabel("failure type (counts in test: " + ", ".join(f"{t}={base['test_type_counts'][t]}" for t in types) + ")"); a.set_title("Share of each failure type caught"); a.set_ylim(0, 1); plt.xticks(rotation=0); fig.tight_layout(); fig.savefig(OUT / "per_failure_type_recall.png", dpi=150); plt.close(fig)
fig, a = plt.subplots(figsize=(8, 4.5)); x = np.arange(4); w = .25
a.bar(x - w, tab["precision"], w, label="precision"); a.bar(x, tab["recall"], w, label="recall"); a.bar(x + w, tab["f1"], w, label="F1")
a.set_xticks(x); a.set_xticklabels([r["model"].replace(" ", "\n", 1) for r in rows], fontsize=8); a.set_ylim(0, 1); a.legend(); a.set_title("Baseline precision / recall / F1 (test set)"); fig.tight_layout(); fig.savefig(OUT / "baseline_prf.png", dpi=150); plt.close(fig)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(tab[["model_key", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "specificity", "mcc", "roc_auc", "pr_auc", "tp", "fp", "fn", "tn", "flagged", "false_alarms_per_true_catch", "precision_at_K_(K=102)", "recall_in_top_5pct"]].round(3).to_string(index=False))
print(tab[["model_key", "precision_ci95", "recall_ci95", "f1_ci95"]].to_string(index=False))
print(json.dumps(base, indent=1, default=str)); print(json.dumps(overlap, indent=1))
print(piv.round(3)); print(pt.pivot(index="failure_type", columns="model_key", values="caught").reindex(types + ["any failure"])[list(M)])
for k, v in dist.items(): print(k, {a: v[a] for a in ("normal_quantiles", "failure_quantiles", "threshold", "pct_failures_above_normal_median", "pct_failures_above_normal_p95", "n_unique_scores")})
print({k: (v["match"], round(v["cv_selection_f1_optimistic"], 3), round(v["test_f1"], 3)) for k, v in saved_check.items()})
