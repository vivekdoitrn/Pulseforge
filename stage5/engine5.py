"""Stage 5 evaluation engine: the Stage 4 DEV/LOCKED protocol and the same 15 folds, with a feature-set switch.
Only `final5_scores.py` may call stage4 `load_locked()` (enforced by tests/test_stage5_protocol.py)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from stage4 import engine as e4          # noqa: E402  (Stage 4 protocol: unchanged, reused)
from src import features as F            # noqa: E402

RESULTS = ROOT / "stage5" / "results"; CACHE = ROOT / "stage5" / "cache"
for p in (RESULTS, CACHE): p.mkdir(parents=True, exist_ok=True)
TYPES = e4.TYPE_COLS

_DEV = None
def dev():
    """The 7,000 DEV rows (sorted by row_index) with the five original sensors + label. Same object as Stage 4."""
    global _DEV
    if _DEV is None: _DEV = e4.load_dev()
    return _DEV

def X_for(fs: str) -> np.ndarray:
    return F.build(dev()[F.ORIGINAL], fs).to_numpy()

def y_dev() -> np.ndarray:
    return dev()["actual_failure"].to_numpy()

def folds():
    return list(e4.folds(dev()))   # identical 15 outer folds as Stage 4

def type_flags() -> pd.DataFrame:
    """Type flags for DEV rows - used only to REPORT per-type recall."""
    return e4.load_type_flags().loc[dev().index]
