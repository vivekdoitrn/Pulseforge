"""Stage 6 Phase 3, AI4I TWF investigation, step 1: DEV-only data audit of Tool Wear Failures (TWF).
DEV rows only (7,000); the locked rows are not read. Nothing here changes a dataset, model, config or historical result.
The Stage 5 audit (stage5/results/audit_twf_hazard_by_wear.csv) used all 10,000 rows including the locked ones; it is NOT reused here, every number below is recomputed on DEV.
Outputs -> stage6/results/phase3/twf_ai4i/ : twf_counts.csv, twf_hazard_by_wear.csv, twf_wear_summary.csv, twf_row_order.csv, twf_region_feature_tests.csv
Usage: python -m stage6.phase3.twf_ai4i.audit"""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from stage6 import engine6 as E
from src import features as F

OUT = E.RESULTS / "phase3" / "twf_ai4i"; OUT.mkdir(parents=True, exist_ok=True)
REGION_MIN = 190            # declared in advance: a round number just below the lowest TWF wear seen in DEV (203); uses ToolWear only, which is known at inference time
BINS = [0, 100, 150, 190, 200, 210, 220, 230, 240, 260]

def load():
    d = E.dev().reset_index(drop=True); fl = E.type_flags().reset_index(drop=True); y = E.y_dev(); d["y"] = y; d["Type"] = E.machine_type().to_numpy()
    for t in E.TYPES: d[t] = fl[t].to_numpy()
    d["any_other_mode"] = (d[["HDF", "PWF", "OSF", "RNF"]].sum(axis=1) > 0).astype(int); return d

def run():
    d = load(); tw = d.TWF == 1; n = len(d)
    # 1. counts and overlap
    rows = [("DEV rows", n), ("TWF rows", int(tw.sum())), ("TWF rows with machine-failure label 1", int(d[tw].y.sum())), ("TWF rows that are TWF only (no HDF/PWF/OSF/RNF flag)", int((tw & (d.any_other_mode == 0)).sum())),
            ("TWF rows also flagged HDF", int((tw & (d.HDF == 1)).sum())), ("TWF rows also flagged PWF", int((tw & (d.PWF == 1)).sum())), ("TWF rows also flagged OSF", int((tw & (d.OSF == 1)).sum())), ("TWF rows also flagged RNF", int((tw & (d.RNF == 1)).sum())),
            ("all failures (label 1)", int(d.y.sum())), ("TWF share of all failures", float(tw.sum() / d.y.sum())), ("TWF base rate", float(tw.mean()))] + [(f"TWF rows of Type {t}", int((tw & (d.Type == t)).sum())) for t in ["L", "M", "H"]]
    pd.DataFrame(rows, columns=["quantity", "value"]).to_csv(OUT / "twf_counts.csv", index=False)
    # 2. hazard of TWF by wear (DEV only)
    d["wbin"] = pd.cut(d.ToolWear, BINS, right=False); h = d.groupby("wbin", observed=True).agg(rows=("TWF", "size"), twf=("TWF", "sum"), other_failures=("any_other_mode", "sum")); h["twf_rate"] = h.twf / h.rows
    lo, hi = [], []
    for k, nn in zip(h.twf, h.rows): lo.append(0.0 if k == 0 else float(stats.beta.ppf(0.025, k, nn - k + 1))); hi.append(1.0 if k == nn else float(stats.beta.ppf(0.975, k + 1, nn - k)))   # exact (Clopper-Pearson) 95% interval
    h["rate_ci_lo"], h["rate_ci_hi"] = lo, hi; h.reset_index().assign(wbin=lambda x: x.wbin.astype(str)).to_csv(OUT / "twf_hazard_by_wear.csv", index=False)
    # 3. wear distribution
    ws = []
    for name, m in [("TWF rows", tw), ("other failure rows (no TWF)", (d.y == 1) & ~tw), ("healthy rows", d.y == 0)]:
        w = d.ToolWear[m]; ws.append({"group": name, "n": int(m.sum()), "min": w.min(), "p10": w.quantile(.1), "median": w.median(), "p90": w.quantile(.9), "max": w.max(), "share_wear_ge_200": float((w >= 200).mean())})
    reg = d.ToolWear >= REGION_MIN; ws.append({"group": f"all rows in region ToolWear>={REGION_MIN}", "n": int(reg.sum()), "min": d.ToolWear[reg].min(), "median": d.ToolWear[reg].median(), "max": d.ToolWear[reg].max(), "share_wear_ge_200": float((d.ToolWear[reg] >= 200).mean())})
    pd.DataFrame(ws).to_csv(OUT / "twf_wear_summary.csv", index=False)
    # 4. row-order artefact: TWF per block of 500 rows of the original file order
    blk = (d.row_index // 500); b = d.groupby(blk).agg(rows=("TWF", "size"), twf=("TWF", "sum")); rng = np.random.default_rng(0); obs = float(b.twf.var()); null = []
    for _ in range(2000):
        sh = rng.permutation(d.TWF.to_numpy()); null.append(pd.Series(sh).groupby(blk.to_numpy()).sum().var())
    b["twf_per_100_rows"] = b.twf / b.rows * 100; b.reset_index().rename(columns={"row_index": "block_of_500_original_rows"}).to_csv(OUT / "twf_row_order.csv", index=False)
    pd.DataFrame([{"statistic": "variance of TWF counts per 500-row block", "observed": obs, "permutation_mean": float(np.mean(null)), "permutation_p_two_sided": float(2 * min(np.mean(np.array(null) >= obs), np.mean(np.array(null) <= obs)))}]).to_csv(OUT / "twf_row_order_test.csv", index=False)
    # 5. inside the high-wear region: does anything except wear differ between TWF rows and HEALTHY rows? (healthy = label 0, so other failure modes do not confound)
    X = F.build(d[E.ORIGINAL], "F8_derived_only"); X["AirTemp"] = d.AirTemp.to_numpy(); X["ProcessTemp"] = d.ProcessTemp.to_numpy(); X["Torque"] = d.Torque.to_numpy(); X["TypeH"] = (d.Type == "H").astype(int).to_numpy(); X["TypeL"] = (d.Type == "L").astype(int).to_numpy()
    grp = reg & ((d.TWF == 1) | (d.y == 0)); res = []
    for c in X.columns:
        a, bb = X.loc[grp & tw, c].to_numpy(), X.loc[grp & ~tw, c].to_numpy(); u = stats.mannwhitneyu(a, bb); res.append({"feature": c, "n_twf": len(a), "n_healthy_in_region": len(bb), "median_twf": float(np.median(a)), "median_healthy": float(np.median(bb)),
                                                                                                                      "auc_twf_vs_healthy": float(u.statistic / (len(a) * len(bb))), "p_raw": float(u.pvalue)})
    R = pd.DataFrame(res).sort_values("p_raw"); m = len(R); p = R.p_raw.to_numpy(); adj = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * p)); R["p_holm"] = adj
    R.to_csv(OUT / "twf_region_feature_tests.csv", index=False)
    pd.set_option("display.width", 220); print(pd.DataFrame(rows).to_string(index=False)); print(h.round(4).to_string()); print(pd.DataFrame(ws).round(1).to_string(index=False)); print(pd.read_csv(OUT / "twf_row_order_test.csv").round(4).to_string(index=False)); print(R.round(4).to_string(index=False))

if __name__ == "__main__": run()
