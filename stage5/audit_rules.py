"""Stage 5 data audit (read-only on the dataset): documented-rule margins for the 27 inconsistent rows, TWF hazard,
row-order artifact. Product Type is used HERE ONLY (to apply the documented OSF limit); it is never a model input."""
import json
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; R = ROOT / "stage5" / "results"
df = pd.read_csv(ROOT / "dataset" / "dataset_ai4.csv")
d = pd.DataFrame({"UDI": df["UDI"], "type": df["Type"], "air": df["Air temperature [K]"], "proc": df["Process temperature [K]"],
                  "rpm": df["Rotational speed [rpm]"], "torque": df["Torque [Nm]"], "wear": df["Tool wear [min]"], "y": df["Machine failure"],
                  "TWF": df["TWF"], "HDF": df["HDF"], "PWF": df["PWF"], "OSF": df["OSF"], "RNF": df["RNF"]})
d["dT"] = d.proc - d.air; d["power"] = d.torque * d.rpm * 2 * np.pi / 60; d["strain"] = d.wear * d.torque
lim = d.type.map({"L": 11000, "M": 12000, "H": 13000})
d["hdf_rule"] = (d.dT < 8.6) & (d.rpm < 1380); d["pwf_rule"] = (d.power < 3500) | (d.power > 9000); d["osf_rule"] = d.strain > lim
d["any_rule"] = d.hdf_rule | d.pwf_rule | d.osf_rule; d["anyflag"] = d[["TWF", "HDF", "PWF", "OSF", "RNF"]].max(axis=1) == 1
out = {}
# 1. do the documented rules match the flags?
for k in ("HDF", "PWF", "OSF"):
    rule = d[k.lower() + "_rule"]; out[f"{k}_rule_vs_flag"] = {"rule_true": int(rule.sum()), "flag_true": int(d[k].sum()), "both": int((rule & (d[k] == 1)).sum()),
        "rule_true_flag_false": int((rule & (d[k] == 0)).sum()), "flag_true_rule_false": int((~rule & (d[k] == 1)).sum())}
out["rule_true_but_label_0"] = int((d.any_rule & (d.y == 0)).sum())
# 2. the 27 inconsistent rows
nf = d[(d.y == 1) & ~d.anyflag]; rn = d[(d.RNF == 1)]
cols = ["UDI", "type", "y", "TWF", "HDF", "PWF", "OSF", "RNF", "dT", "rpm", "power", "strain", "wear", "air"]
nf[cols].round(2).to_csv(R / "audit_noflag_failures.csv", index=False); rn[cols].round(2).to_csv(R / "audit_rnf_rows.csv", index=False)
out["noflag_failures"] = {"n": len(nf), "any_documented_rule_true": int(nf.any_rule.sum()),
    "wear_range": [int(nf.wear.min()), int(nf.wear.max())], "wear_ge_200": int((nf.wear >= 200).sum()),
    "min_distance_to_rule": {"dT_minus_8.6": float((nf.dT - 8.6).min()), "power_to_3500_or_9000": float(np.minimum(nf.power - 3500, 9000 - nf.power).min()),
                             "strain_margin_to_limit": float((lim[nf.index] - nf.strain).min())}}
out["rnf_rows"] = {"n": len(rn), "label_1": int(rn.y.sum()), "also_other_flag": int((rn[["TWF", "HDF", "PWF", "OSF"]].max(axis=1) == 1).sum()),
                   "any_documented_rule_true": int(rn.any_rule.sum())}
# 3. TWF hazard by tool wear (upper bound for what any model can do for TWF from wear alone)
bins = [0, 100, 150, 190, 200, 210, 220, 230, 240, 260]
d["wbin"] = pd.cut(d.wear, bins, right=False); h = d.groupby("wbin", observed=True).agg(rows=("y", "size"), twf=("TWF", "sum")); h["rate"] = h.twf / h.rows
h.to_csv(R / "audit_twf_hazard_by_wear.csv"); out["twf"] = {"flagged": int(d.TWF.sum()), "wear_range_of_twf_rows": [int(d[d.TWF == 1].wear.min()), int(d[d.TWF == 1].wear.max())],
    "rows_wear_ge_200": int((d.wear >= 200).sum()), "twf_rate_wear_ge_200": float(d[d.wear >= 200].TWF.mean()), "twf_rate_wear_lt_200": float(d[d.wear < 200].TWF.mean()),
    "twf_only_failures": int(((d.TWF == 1) & (d[["HDF", "PWF", "OSF", "RNF"]].max(axis=1) == 0)).sum())}
# 4. row-order artifact
d["block"] = (d.index // 500); b = d.groupby("block").agg(rows=("y", "size"), failures=("y", "sum"), hdf=("HDF", "sum"), pwf=("PWF", "sum"), osf=("OSF", "sum"), twf=("TWF", "sum"),
    air=("air", "mean"), proc=("proc", "mean"), dT=("dT", "mean"), rpm=("rpm", "mean"), hdf_cond=("hdf_rule", "sum")); b["fail_rate"] = b.failures / b.rows
b.round(3).to_csv(R / "audit_row_blocks.csv")
blk = (d.index >= 4000) & (d.index < 5000)
out["row_order"] = {"failures_in_4001_5000": int(d.y[blk].sum()), "of_total": int(d.y.sum()), "hdf_in_block": int(d.HDF[blk].sum()), "hdf_total": int(d.HDF.sum()),
    "hdf_rule_condition_rows_in_block": int(d.hdf_rule[blk].sum()), "hdf_rule_condition_rows_total": int(d.hdf_rule.sum()),
    "mean_air_block": float(d.air[blk].mean()), "mean_air_rest": float(d.air[~blk].mean()), "mean_dT_block": float(d.dT[blk].mean()), "mean_dT_rest": float(d.dT[~blk].mean()),
    "failure_rate_block": float(d.y[blk].mean()), "failure_rate_rest": float(d.y[~blk].mean()),
    "failure_rate_non_hdf_in_block": float(((d.y == 1) & (d.HDF == 0))[blk].mean()), "failure_rate_non_hdf_rest": float(((d.y == 1) & (d.HDF == 0))[~blk].mean()),
    "corr_row_index_vs_air": float(np.corrcoef(d.index, d.air)[0, 1])}
# 5. air temperature versus row index (how smooth is it? a random walk would be strongly autocorrelated)
out["air_lag1_autocorr"] = float(pd.Series(d.air).autocorr(1)); out["dT_lag1_autocorr"] = float(pd.Series(d.dT).autocorr(1))
(R / "audit_summary.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
print(b.round(2).to_string()); print(h.round(4).to_string())
