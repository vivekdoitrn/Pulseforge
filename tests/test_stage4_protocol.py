"""Stage 4 protocol tests: the locked rows must only be read by stage4/final_scores.py, and the DEV/LOCKED split must be clean."""
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

def test_only_final_scores_reads_locked_rows():
    offenders = []
    for p in (ROOT / "stage4").glob("*.py"):
        if p.name in ("engine.py", "final_scores.py"):
            continue
        if re.search(r"\bload_locked\s*\(", p.read_text()):
            offenders.append(p.name)
    assert offenders == [], f"These tuning/analysis scripts read the locked rows: {offenders}"

def test_dev_and_locked_are_disjoint_and_complete():
    from stage4 import engine
    dev, locked = engine.load_dev(), engine.load_locked()
    assert len(dev) == 7000 and len(locked) == 3000
    assert set(dev["row_index"]).isdisjoint(set(locked["row_index"]))
    assert engine.FEATURES == ["AirTemp", "ProcessTemp", "RotSpeed", "Torque", "ToolWear"]
    assert list(dev.columns).count("actual_failure") == 1 and not set(engine.TYPE_COLS) & set(dev.columns)

def test_outer_folds_are_shared_and_disjoint_from_nothing_else():
    from stage4 import engine
    dev = engine.load_dev(); f = list(engine.folds(dev))
    assert len(f) == 15
    for i, rep, tr, te in f:
        assert set(tr).isdisjoint(set(te)) and len(tr) == 5600 and len(te) == 1400
    # every DEV row is tested exactly once per repeat
    for rep in range(3):
        seen = np.concatenate([te for i, r, tr, te in f if r == rep]); assert len(set(seen)) == 7000

def test_resampling_only_touches_training_rows():
    from stage4.run_cv import resample_training
    X = np.random.default_rng(0).normal(size=(200, 5)); y = np.r_[np.ones(10), np.zeros(190)].astype(int)
    X2, y2 = resample_training(X, y, "ros", 0.5, 1)
    assert len(y2) > len(y) and (y == np.r_[np.ones(10), np.zeros(190)]).all()   # input untouched, output only larger
