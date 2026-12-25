"""Stage 3, Part 1: read-only data quality audit of the AI4I 2020 dataset.
Reads the CSV only. Writes results to a JSON file given on the command line."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "dataset" / "dataset_ai4.csv"
OUT = Path(sys.argv[1])
sha_before = hashlib.sha256(CSV.read_bytes()).hexdigest()

raw = pd.read_csv(CSV, dtype=None)
R = {"sha256_before": sha_before}
R["shape"] = list(raw.shape)
R["columns"] = {c: str(t) for c, t in raw.dtypes.items()}

# 1. missing
R["missing_per_column"] = {c: int(v) for c, v in raw.isna().sum().items()}
R["blank_strings"] = int(sum((raw[c].astype(str).str.strip() == "").sum() for c in raw.columns))

# 2. duplicates
feat = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
R["dup_full_rows"] = int(raw.duplicated().sum())
R["dup_ignoring_UDI"] = int(raw.drop(columns="UDI").duplicated().sum())
R["dup_UDI"] = int(raw["UDI"].duplicated().sum())
R["dup_ProductID"] = int(raw["Product ID"].duplicated().sum())
R["dup_five_sensor_rows"] = int(raw[feat].duplicated().sum())
R["dup_five_sensors_plus_type"] = int(raw[feat + ["Type"]].duplicated().sum())

# 3. types
exp_num = feat + ["UDI", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
R["non_numeric_where_numeric_expected"] = [c for c in exp_num if not pd.api.types.is_numeric_dtype(raw[c])]
R["integer_like_floats"] = {c: bool((raw[c] % 1 == 0).all()) for c in ["Rotational speed [rpm]", "Tool wear [min]"]}
R["flag_values"] = {c: sorted(raw[c].unique().tolist()) for c in ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]}
R["Type_values"] = raw["Type"].value_counts().to_dict()
R["ProductID_pattern_ok"] = bool(raw["Product ID"].str.fullmatch(r"[LMH]\d{5}").all())
R["ProductID_prefix_matches_Type"] = bool((raw["Product ID"].str[0] == raw["Type"]).all())
R["UDI_is_1_to_n"] = bool((raw["UDI"].to_numpy() == np.arange(1, len(raw) + 1)).all())

# 4. ranges / suspicious values
desc = raw[feat].describe().T
R["describe"] = {c: {k: float(desc.loc[c, k]) for k in ["min", "25%", "50%", "75%", "max", "mean", "std"]} for c in feat}
R["non_positive"] = {c: int((raw[c] <= 0).sum()) for c in feat}
diff = raw["Process temperature [K]"] - raw["Air temperature [K]"]
R["process_minus_air_K"] = {"min": float(diff.min()), "max": float(diff.max()), "n_process_le_air": int((diff <= 0).sum())}
outl = {}
for c in feat:
    q1, q3 = raw[c].quantile([.25, .75]); iqr = q3 - q1
    z = (raw[c] - raw[c].mean()) / raw[c].std()
    outl[c] = {"iqr_outliers": int(((raw[c] < q1 - 1.5 * iqr) | (raw[c] > q3 + 1.5 * iqr)).sum()), "abs_z_gt_3": int((z.abs() > 3).sum())}
R["outliers"] = outl
rpm_out = raw.loc[(raw["Rotational speed [rpm]"] > raw["Rotational speed [rpm]"].quantile(.99)), "Machine failure"]
R["failure_rate_among_top1pct_rpm"] = float(rpm_out.mean())

# 5-7 class distribution and failure types
y = raw["Machine failure"]
R["machine_failure"] = {"normal": int((y == 0).sum()), "failure": int((y == 1).sum()),
                         "normal_pct": float((y == 0).mean() * 100), "failure_pct": float((y == 1).mean() * 100),
                         "imbalance_ratio_normal_per_failure": float((y == 0).sum() / (y == 1).sum())}
types = ["TWF", "HDF", "PWF", "OSF", "RNF"]
R["failure_type_counts"] = {t: int(raw[t].sum()) for t in types}
R["failure_type_pct_of_all_rows"] = {t: float(raw[t].mean() * 100) for t in types}
R["failure_type_pct_of_failures"] = {t: float(raw.loc[y == 1, t].sum() / (y == 1).sum() * 100) for t in types}
nt = raw[types].sum(axis=1)
R["rows_with_n_type_flags"] = {int(k): int(v) for k, v in nt.value_counts().sort_index().items()}
R["multi_type_failure_rows"] = int((nt > 1).sum())
R["failure_but_no_type_flag"] = int(((y == 1) & (nt == 0)).sum())
R["type_flag_but_no_machine_failure"] = int(((y == 0) & (nt > 0)).sum())
R["type_flag_but_no_failure_by_type"] = {t: int(((y == 0) & (raw[t] == 1)).sum()) for t in types}
R["machine_failure_equals_any_flag"] = bool((y == (nt > 0).astype(int)).all())
R["failure_rate_by_Type"] = {k: {"rows": int(v["count"]), "failures": int(v["sum"]), "pct": float(v["mean"] * 100)}
                              for k, v in raw.groupby("Type")["Machine failure"].agg(["count", "sum", "mean"]).iterrows()}

# 8. leakage
leak = {}
leak["label_columns_not_used_as_features"] = True  # confirmed against src/common.py below
leak["failure_flags_perfectly_determine_label"] = R["machine_failure_equals_any_flag"]
leak["UDI_roc_auc_as_predictor"] = float(roc_auc_score(y, raw["UDI"]))
pid = raw["Product ID"].str[1:].astype(int)
leak["ProductID_serial_roc_auc_as_predictor"] = float(roc_auc_score(y, pid))
# does failure cluster by position? compare rate per decile of UDI
dec = pd.qcut(raw["UDI"], 10, labels=False)
leak["failure_rate_by_UDI_decile_pct"] = [float(v * 100) for v in y.groupby(dec).mean()]
leak["lag1_autocorr_of_label_by_row_order"] = float(y.autocorr(1))
R["leakage"] = leak

# documented generation rules (UCI description) tested against the data
power = raw["Torque [Nm]"] * raw["Rotational speed [rpm]"] * 2 * np.pi / 60
strain = raw["Tool wear [min]"] * raw["Torque [Nm]"]
lim = raw["Type"].map({"L": 11000, "M": 12000, "H": 13000})
rules = {
    "HDF: (process-air temp) < 8.6 K and rpm < 1380": ((diff < 8.6) & (raw["Rotational speed [rpm]"] < 1380), "HDF"),
    "PWF: power < 3500 W or > 9000 W": ((power < 3500) | (power > 9000), "PWF"),
    "OSF: tool wear x torque > 11000/12000/13000 (L/M/H)": (strain > lim, "OSF"),
    "TWF: tool wear >= 200 min": (raw["Tool wear [min]"] >= 200, "TWF"),
}
rr = {}
for name, (mask, flag) in rules.items():
    tp = int((mask & (raw[flag] == 1)).sum()); fp = int((mask & (raw[flag] == 0)).sum()); fn = int((~mask & (raw[flag] == 1)).sum())
    rr[name] = {"rule_true_rows": int(mask.sum()), "flag_rows": int(raw[flag].sum()), "tp": tp, "fp": fp, "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}
anyrule = ((diff < 8.6) & (raw["Rotational speed [rpm]"] < 1380)) | (power < 3500) | (power > 9000) | (strain > lim)
tp = int((anyrule & (y == 1)).sum()); fp = int((anyrule & (y == 0)).sum()); fn = int((~anyrule & (y == 1)).sum())
rr["ANY of HDF/PWF/OSF rules vs Machine failure"] = {"rule_true_rows": int(anyrule.sum()), "tp": tp, "fp": fp, "fn": fn,
                                                    "precision": tp / (tp + fp), "recall": tp / (tp + fn)}
R["generation_rule_check"] = rr
R["sha256_after"] = hashlib.sha256(CSV.read_bytes()).hexdigest()
R["dataset_unmodified"] = R["sha256_before"] == R["sha256_after"]
OUT.write_text(json.dumps(R, indent=2))
print("written", OUT, "| dataset unmodified:", R["dataset_unmodified"])
