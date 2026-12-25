"""Stage 3 Part 1, follow-up diagnostics (read-only)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
raw = pd.read_csv(ROOT / "dataset" / "dataset_ai4.csv")
y = raw["Machine failure"]; types = ["TWF", "HDF", "PWF", "OSF", "RNF"]
power = raw["Torque [Nm]"] * raw["Rotational speed [rpm]"] * 2 * np.pi / 60
diff = raw["Process temperature [K]"] - raw["Air temperature [K]"]
strain = raw["Tool wear [min]"] * raw["Torque [Nm]"]
lim = raw["Type"].map({"L": 11000, "M": 12000, "H": 13000})
rule = ((diff < 8.6) & (raw["Rotational speed [rpm]"] < 1380)) | (power < 3500) | (power > 9000) | (strain > lim)
E = {}
# spike block
raw["blk"] = (raw["UDI"] - 1) // 500
rate = raw.groupby("blk")["Machine failure"].mean() * 100
E["failure_pct_per_500_row_block"] = {int(k): round(float(v), 1) for k, v in rate.items()}
hot = raw[(raw["UDI"] >= 4001) & (raw["UDI"] <= 5000)]
E["hot_block_4001_5000"] = {"rows": len(hot), "failures": int(hot["Machine failure"].sum()),
    "type_flag_counts": {t: int(hot[t].sum()) for t in types},
    "mean_air_temp": float(hot["Air temperature [K]"].mean()), "mean_process_temp": float(hot["Process temperature [K]"].mean()),
    "rest_mean_air_temp": float(raw.loc[~raw.index.isin(hot.index), "Air temperature [K]"].mean()),
    "mean_rpm": float(hot["Rotational speed [rpm]"].mean()), "rest_mean_rpm": float(raw.loc[~raw.index.isin(hot.index), "Rotational speed [rpm]"].mean())}
first, last = hot["UDI"].min(), hot["UDI"].max()
hdf = raw[raw["HDF"] == 1]["UDI"]; E["HDF_UDI_range"] = [int(hdf.min()), int(hdf.max())]
E["HDF_in_4001_5000"] = int(((hdf >= 4001) & (hdf <= 5000)).sum()); E["HDF_total"] = int(len(hdf))
# unexplained failures
unc = raw[(y == 1) & ~rule]
E["failures_not_explained_by_HDF_PWF_OSF_rules"] = int(len(unc))
E["of_which_flag_pattern"] = {"TWF_only": int(((unc["TWF"] == 1) & (unc[["HDF","PWF","OSF","RNF"]].sum(axis=1) == 0)).sum()),
    "RNF_set": int((unc["RNF"] == 1).sum()), "no_flag_at_all": int((unc[types].sum(axis=1) == 0).sum())}
E["unexplained_no_flag_rows_UDI"] = unc.loc[unc[types].sum(axis=1) == 0, "UDI"].tolist()
E["unexplained_no_flag_tool_wear"] = unc.loc[unc[types].sum(axis=1) == 0, "Tool wear [min]"].tolist()
E["TWF_tool_wear_range"] = [float(raw.loc[raw.TWF == 1, "Tool wear [min]"].min()), float(raw.loc[raw.TWF == 1, "Tool wear [min]"].max())]
E["rows_tool_wear_ge_200"] = int((raw["Tool wear [min]"] >= 200).sum())
E["RNF_rows"] = {"total": int(raw.RNF.sum()), "with_machine_failure_1": int(((raw.RNF == 1) & (y == 1)).sum()),
                 "with_machine_failure_0": int(((raw.RNF == 1) & (y == 0)).sum())}
# how many rule-explained failures have the rule satisfied exactly; rows where rule true but label 0
E["rule_true_but_label_0"] = int((rule & (y == 0)).sum())
# failures per physical mode when overlapping
E["failure_rows_by_flag_combination"] = raw.loc[y == 1, types].astype(str).agg("".join, axis=1).value_counts().to_dict()
# columns the project loads (leakage check against src/common.py)
sys.path.insert(0, str(ROOT))
from src import common
df = common.load_dataset()
E["project_columns_loaded"] = list(df.columns)
E["project_model_features"] = common.FEATURES
E["failure_type_columns_loaded_by_project"] = [c for c in types if c in df.columns]
Path(sys.argv[1]).write_text(json.dumps(E, indent=2)); print(json.dumps(E, indent=2))
