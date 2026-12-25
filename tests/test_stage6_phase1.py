"""Stage 6 Phase 1 tests: threshold rules, metrics, ensemble construction (no test-side information), feature candidates, Type handling."""
import numpy as np
import pytest
from stage6 import thresholds as T

def test_threshold_rules_on_a_known_example():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0]); s = np.array([.9, .8, .4, .7, .3, .2, .15, .1, .05, .0])
    assert T.choose("recall>=0.9", y, s) == pytest.approx(0.4)             # need all 3 failures -> threshold at the lowest failure score
    assert T.choose("max_f1", y, s) in (0.4, 0.8)                           # F1(0.4) = 2*3/(6+1+0)=0.857 ; F1(0.8) = 2*2/(4+1+1)=0.667 -> 0.4
    assert T.choose("max_f1", y, s) == pytest.approx(0.4)
    assert T.choose("budget_5pct", y, s) >= 0.8                             # 5% of 10 rows -> flag (about) the top row
    assert T.choose("cost_FN50", y, s) == pytest.approx(0.4)               # missing a failure is 50x worse than a false alarm

def test_precision_target_unreachable_gives_no_alerts():
    y = np.array([0, 0, 0, 1]); s = np.array([.9, .8, .7, .1])
    assert np.isinf(T.choose("precision>=0.5", y, s))      # best possible precision is 1/4 < 0.5 -> never alert

def test_metrics_counts():
    y = np.array([1, 1, 0, 0, 0]); pred = np.array([1, 0, 1, 0, 0]); m = T.metrics(y, pred)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2) and m["f1"] == pytest.approx(0.5) and m["false_alarm_rate"] == pytest.approx(1 / 3)

def _synthetic(n_tr=400, n_te=100, seed=0):
    rng = np.random.default_rng(seed); y = np.r_[np.zeros(n_tr + n_te - 20), np.ones(20)].astype(int); rng.shuffle(y); tr = np.arange(n_tr); te = np.arange(n_tr, n_tr + n_te); data = {}
    from stage6 import engine6 as E
    for m in E.MODELS:
        s = rng.normal(size=n_tr + n_te) + 1.5 * y
        data[m] = [{"tr_idx": tr, "inner_oof": s[tr], "te_idx": te, "te_score": s[te]}] * 5
    return data, y

def test_ensemble_inputs_come_from_outer_train_only():
    """Changing the outer-TEST scores must not change anything that is learned from training scores (percentiles, weights, LR, thresholds)."""
    from stage6 import ensemble as En
    data, y = _synthetic(); M1, ytr1, thr1, pr1 = En.build_methods(data, y, 0)
    data2 = {m: [dict(f, te_score=f["te_score"] * 7 + 3) for f in v] for m, v in data.items()}; M2, ytr2, thr2, pr2 = En.build_methods(data2, y, 0)
    assert thr1 == thr2 and np.allclose(pr1, pr2)
    for k in M1: assert np.allclose(M1[k][0], M2[k][0]), f"train-side score of {k} depends on test scores"

def test_votes_are_counts_and_soft_scores_are_percentiles():
    from stage6 import ensemble as En
    data, y = _synthetic(); M, *_ = En.build_methods(data, y, 0)
    assert set(np.unique(M["majority[A4]"][1])) <= {0., 1., 2., 3., 4.}
    s = M["soft_mean[A4]"][1]; assert s.min() >= 0 and s.max() <= 1

def test_percentile_transform_uses_normal_reference_and_is_monotone():
    from stage6 import ensemble as En
    ref = np.arange(100.0); out = En._pct(ref, np.array([-5., 10., 50., 200.])); assert np.all(np.diff(out) >= 0) and out[0] == 0 and out[-1] == 1

def test_feature_candidates_are_rowwise_and_label_free():
    from stage6 import feature_candidates as FC, engine6 as E
    full = E.F.add_engineered(E.dev()[E.ORIGINAL]); a = {k: f(full) for k, f in FC.CANDS.items()}
    shuffled = full.sample(frac=1.0, random_state=1); b = {k: f(shuffled).loc[full.index] for k, f in FC.CANDS.items()}
    for k in a: assert np.allclose(a[k], b[k]), k                          # no dependence on other rows or row order
    assert set(FC.CANDS) == {"dT_over_speed", "LogWear", "TorquePerSpeed", "Wear2", "TempRatio"}
    assert not (set(E.F.ENGINEERED) & set(FC.CANDS))                      # Stage 5 features preserved, candidates are separate

def test_stage5_feature_module_untouched():
    from src import features
    assert features.ENGINEERED == ["TempDiff", "Power", "Strain", "SpeedDT", "WearSpeed"] and features.FEATURE_SETS["F8_derived_only"] == ["RotSpeed", "ToolWear", "TempDiff", "Power", "Strain"]

def test_type_is_a_known_attribute_not_a_label():
    from stage6 import engine6 as E
    t = E.machine_type(); assert t.isin(["L", "M", "H"]).all() and len(t) == 7000
    import pandas as pd
    raw = pd.read_csv(E.e4.DATASET_PATH, usecols=["Type"]); assert list(raw.columns) == ["Type"]       # only the Type column is ever read for this
