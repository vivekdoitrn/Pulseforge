"""NASA Milling splits: leave-one-CASE-out only. Runs inside a case are sequential and strongly correlated (same material, settings and tool), so splitting by run would leak.
Guarantee used by every fit: a held-out case contributes nothing to training, scaling, thresholds or model selection - checked by assert_case_disjoint."""
import numpy as np

def loco(case: np.ndarray, usable: np.ndarray):
    """Yield (held_out_case, train_idx, test_idx) over usable runs."""
    idx = np.flatnonzero(usable)
    for c in sorted(set(case[idx].tolist())):
        yield c, idx[case[idx] != c], idx[case[idx] == c]

def inner_loco(case: np.ndarray, train_idx: np.ndarray):
    """Leave-one-case-out inside a training set (used to choose thresholds without touching the held-out case)."""
    for c in sorted(set(case[train_idx].tolist())):
        yield c, train_idx[case[train_idx] != c], train_idx[case[train_idx] == c]

def assert_case_disjoint(case: np.ndarray, fit_idx: np.ndarray, held_out_cases):
    bad = set(case[fit_idx].tolist()) & set(held_out_cases)
    assert not bad, f"held-out case(s) {sorted(bad)} leaked into fitting"
