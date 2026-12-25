"""Derived (engineered) features for PulseForge, Stage 5.

Design rules (each one is unit-tested in tests/test_stage5_features.py):
  * Every feature is a ROW-WISE formula of the five original sensor columns. A row's value never depends on any
    other row, on the failure label, on the failure-type flags or on the product Type, so computing features
    before or after splitting gives identical numbers and nothing can leak.
  * Features are continuous physical quantities. No documented rule threshold (8.6 K, 1,380 rpm, 3,500 / 9,000 W,
    11,000 to 13,000 minNm) is hard-coded here: a threshold flag would simply hand the model the label rule.
  * Anything that must be LEARNED from data (scaling) is still fitted on training rows only, inside each model.

Feature meanings (why each could help):
  TempDiff   = ProcessTemp - AirTemp          heat that must be carried away; small values mean poor dissipation (HDF)
  Power      = Torque * RotSpeed * 2*pi/60    mechanical power in watts; too low or too high means power failure (PWF)
  Strain     = ToolWear * Torque              load accumulated on a worn tool; large values mean overstrain (OSF)
  SpeedDT    = RotSpeed * TempDiff            crude cooling-capacity proxy: slow AND small temperature gap together
  WearSpeed  = ToolWear * RotSpeed            cutting distance proxy for wear (exploratory)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ORIGINAL = ["AirTemp", "ProcessTemp", "RotSpeed", "Torque", "ToolWear"]
ENGINEERED = ["TempDiff", "Power", "Strain", "SpeedDT", "WearSpeed"]

FEATURE_SETS: dict[str, list[str]] = {
    "F0_original": ORIGINAL,
    "F1_dT": ORIGINAL + ["TempDiff"],
    "F2_power": ORIGINAL + ["Power"],
    "F3_strain": ORIGINAL + ["Strain"],
    "F4_dT_power": ORIGINAL + ["TempDiff", "Power"],
    "F5_core3": ORIGINAL + ["TempDiff", "Power", "Strain"],
    "F6_core3_extra": ORIGINAL + ["TempDiff", "Power", "Strain", "SpeedDT", "WearSpeed"],
    # without the absolute temperatures (they drift slowly through the file and act as a row-position proxy)
    "F7_core3_noabs": ["RotSpeed", "Torque", "ToolWear", "TempDiff", "Power", "Strain"],
    "F8_derived_only": ["RotSpeed", "ToolWear", "TempDiff", "Power", "Strain"],
}


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with all engineered columns added. `df` needs only the five original sensor columns."""
    missing = [c for c in ORIGINAL if c not in df.columns]
    if missing:
        raise ValueError(f"Missing original sensor column(s): {missing}")
    out = df.copy()
    out["TempDiff"] = out["ProcessTemp"] - out["AirTemp"]
    out["Power"] = out["Torque"] * out["RotSpeed"] * 2.0 * np.pi / 60.0
    out["Strain"] = out["ToolWear"] * out["Torque"]
    out["SpeedDT"] = out["RotSpeed"] * out["TempDiff"]
    out["WearSpeed"] = out["ToolWear"] * out["RotSpeed"]
    return out


def build(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """The model-input table for `feature_set`: only the columns of that set, in a fixed order."""
    if feature_set not in FEATURE_SETS:
        raise KeyError(f"Unknown feature set {feature_set!r}; choose from {list(FEATURE_SETS)}")
    return add_engineered(df)[FEATURE_SETS[feature_set]]
