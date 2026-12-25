"""Stage 5: engineered features are row-wise, label-free and leakage-safe; protocol is unchanged."""
import re
from pathlib import Path
import numpy as np, pandas as pd
import pytest
from src import features as F

ROOT = Path(__file__).resolve().parent.parent

def _df(n=200, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"AirTemp": r.normal(300, 2, n), "ProcessTemp": r.normal(310, 2, n), "RotSpeed": r.normal(1500, 150, n),
                         "Torque": r.normal(40, 10, n), "ToolWear": r.integers(0, 250, n).astype(float)})

def test_formulas():
    d = pd.DataFrame({"AirTemp": [300.0], "ProcessTemp": [309.5], "RotSpeed": [1500.0], "Torque": [40.0], "ToolWear": [100.0]})
    o = F.add_engineered(d).iloc[0]
    assert o.TempDiff == pytest.approx(9.5) and o.Strain == pytest.approx(4000.0)
    assert o.Power == pytest.approx(40 * 1500 * 2 * np.pi / 60) and o.SpeedDT == pytest.approx(1500 * 9.5)

def test_features_are_row_wise_no_cross_row_information():
    d = _df(); full = F.add_engineered(d); part = F.add_engineered(d.iloc[10:50])
    pd.testing.assert_frame_equal(full.iloc[10:50], part)             # same numbers whatever other rows are present
    shuffled = F.add_engineered(d.sample(frac=1, random_state=1)).loc[d.index]
    pd.testing.assert_frame_equal(full, shuffled)                      # order-independent

def test_inputs_are_only_the_five_sensors_no_labels_flags_or_type():
    d = _df(); d["actual_failure"] = 1; d["TWF"] = 1; d["Type"] = "L"
    out = F.build(d, "F5_core3")
    forbidden = {"actual_failure", "TWF", "HDF", "PWF", "OSF", "RNF", "Type", "UDI", "Product_ID", "row_index"}
    assert not forbidden & set(out.columns)
    changed = d.assign(actual_failure=0, TWF=0, Type="H")
    pd.testing.assert_frame_equal(F.build(changed, "F5_core3"), out)   # labels/flags/type cannot influence features

def test_feature_sets_valid_and_columns_ordered():
    for name, cols in F.FEATURE_SETS.items():
        assert len(set(cols)) == len(cols) and set(cols) <= set(F.ORIGINAL + F.ENGINEERED), name
        assert list(F.build(_df(), name).columns) == cols
    assert F.FEATURE_SETS["F0_original"] == F.ORIGINAL

def test_source_has_no_hardcoded_rule_thresholds():
    src = (ROOT / "src" / "features.py").read_text()
    code = "\n".join(l for l in src.splitlines() if not l.strip().startswith(("#", '"""')))
    code = re.sub(r'""".*?"""', "", src, flags=re.S)
    for bad in ("8.6", "1380", "3500", "9000", "11000", "12000", "13000"):
        assert bad not in code, f"threshold {bad} must not appear in executable feature code"

def test_missing_column_raises():
    with pytest.raises(ValueError):
        F.add_engineered(_df().drop(columns=["Torque"]))

def test_original_dataset_file_untouched():
    import hashlib
    h = hashlib.sha256((ROOT / "dataset" / "dataset_ai4.csv").read_bytes()).hexdigest()
    assert h == "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
