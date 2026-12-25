"""Stage 6 Phase 3, NASA Milling workstream tests. All data here is SYNTHETIC and exists only to test the code; it is never used for any reported result.
Tests that need the real dataset are skipped until stage6/data/nasa_milling/mill.zip exists."""
import zipfile
import numpy as np, pandas as pd, pytest
from pathlib import Path
from scipy.io import savemat
from stage6.phase3.nasa import data as D, features as FE, labels as L, splits as S, experiments as X

def synth_meta(n_cases=6, runs=12, seed=0):
    rng = np.random.default_rng(seed); rows = []
    for c in range(1, n_cases + 1):
        for r in range(runs): rows.append({"case": c, "run": r + 1, "VB": 0.03 + 0.5 * r / (runs - 1) + rng.normal(0, .01), "time": r, "DOC": 1.5 + (c % 2), "feed": 0.25 + 0.25 * (c % 2), "material": 1 + c % 2})
    m = pd.DataFrame(rows); m["order_in_case"] = m.groupby("case")["run"].rank(method="first").astype(int); return m

def synth_X(meta, seed=1):
    rng = np.random.default_rng(seed); vb = meta.VB.to_numpy(); return np.column_stack([vb * 5 + rng.normal(0, .2, len(vb)), vb * -3 + rng.normal(0, .2, len(vb))] + [rng.normal(0, 1, len(vb)) for _ in range(4)])

def test_channel_features_known_signal():
    t = np.arange(9000) / 250.0; x = 2.0 * np.sin(2 * np.pi * 20 * t); f = dict(zip(FE.NAMES, FE.channel_features(x)))
    assert abs(f["rms"] - 2 / np.sqrt(2)) < 1e-2 and abs(f["peak"] - 2) < 0.01 and abs(f["kurt"] + 1.5) < 0.05 and abs(f["centroid_hz"] - 20) < 0.5
    assert abs(f["band10_30"] - 1) < 0.01 and abs(sum(f[k] for k in ("band0_10", "band10_30", "band30_60", "band60_125")) - 1) < 1e-6 and abs(f["crest"] - np.sqrt(2)) < 1e-2

def test_features_use_each_run_independently():
    rng = np.random.default_rng(0); sig = rng.normal(size=(4, 6, 500)); a = FE.build(sig, D.CHANNELS); b = FE.build(sig[[2]], D.CHANNELS)
    assert a.shape == (4, 78) and np.allclose(a.iloc[2].to_numpy(), b.iloc[0].to_numpy())

def test_labels_threshold_and_missing_vb_never_filled():
    m = pd.DataFrame({"VB": [0.1, 0.2, 0.3, np.nan, 0.45]}); w = L.worn(m, 0.3)
    assert w[:3].tolist() == [0, 0, 1] and np.isnan(w[3]) and w[4] == 1 and L.healthy(m).tolist() == [True, False, False, False, False] and L.usable(m).tolist() == [True, True, True, False, True]

def test_loco_splits_are_by_case_and_disjoint():
    m = synth_meta(); case = m.case.to_numpy(); seen = set()
    for c, tr, te in S.loco(case, np.ones(len(m), bool)):
        assert set(case[te]) == {c} and c not in set(case[tr]); seen.add(c)
    assert seen == set(case); 
    with pytest.raises(AssertionError): S.assert_case_disjoint(case, np.array([0, 1]), {case[0]})

def test_held_out_cases_never_reach_any_fit_and_detectors_see_only_healthy_runs():
    m = synth_meta(); Xm = synth_X(m); Xm[:, 0] = np.arange(len(m)); calls = []                      # column 0 = row id, so the spy can see which runs a fit used
    def factory(model, params):
        def f(Xf, yf, Xq): calls.append((model, set(m.case.to_numpy()[Xf[:, 0].astype(int)]), set(m.case.to_numpy()[Xq[:, 0].astype(int)]), m.VB.to_numpy()[Xf[:, 0].astype(int)].copy())); return np.random.default_rng(0).random(len(Xq))
        return f
    for model in ("if", "rf"):
        calls.clear(); R = X.run_threshold(Xm, m.reset_index(drop=True), 0.3, [model], factory); n_cases = m.case.nunique()
        assert len(calls) == n_cases * n_cases                          # per outer case: (n_cases-1) inner fits + 1 outer fit
        for k in range(n_cases):
            block = calls[k * n_cases:(k + 1) * n_cases]; outer_query = block[-1][2]; assert len(outer_query) == 1
            for _, fit_cases, q_cases, _ in block: assert not (fit_cases & q_cases) and not (fit_cases & outer_query)   # the held-out case is in no fit, inner or outer
            if model == "if":
                for _, _, _, vb in block: assert (vb < L.HEALTHY_MM).all()                                        # healthy-only fitting for the detectors
        assert set(R.case) == set(m.case)

def test_end_to_end_on_synthetic_signal_and_baselines():
    m = synth_meta(); Xm = synth_X(m); R = X.run_threshold(Xm, m, 0.3, ["rf", "if", "prevalence", "run_order"]); M = X.summarize(R).set_index("model")
    assert M.loc["rf", "pr_auc"] > 0.8 and M.loc["if", "roc_auc"] > 0.6 and M.loc["run_order", "roc_auc"] > 0.8
    assert abs(M.loc["prevalence", "pr_auc"] - M.loc["prevalence", "prevalence"]) < 0.1 and abs(M.loc["prevalence", "roc_auc"] - 0.5) < 0.2        # a prevalence-only score carries no run-level information (small leave-one-case-out offsets are expected)

def test_case_bootstrap_resamples_whole_cases():
    m = synth_meta(); Xm = synth_X(m); R = X.run_threshold(Xm, m, 0.3, ["rf"]); ci_ap, ci_roc = X.case_bootstrap(R, B=200); assert ci_ap[0] <= ci_ap[1] and ci_roc[0] <= ci_roc[1]

def test_loader_roundtrip_and_validation(tmp_path):
    n, T = 6, 9000; rng = np.random.default_rng(0); dt = [(k, "O") for k in D.META + D.CHANNELS]; arr = np.empty((1, n), dtype=dt)
    for i in range(n):
        for k in D.META: arr[0, i][k] = float(i // 3 + 1) if k == "case" else (float(i + 1) if k == "run" else (np.array([]) if (k == "VB" and i == 4) else 0.1 * (i + 1)))
        for c in D.CHANNELS: arr[0, i][c] = rng.normal(size=(T, 1))
    p = tmp_path / "mill.mat"; savemat(str(p), {"mill": arr}); meta, sig = D.load_runs(p, exclude={})
    assert sig.shape == (6, 6, 9000) and meta.VB.isna().sum() == 1 and meta.case.nunique() == 2 and list(meta.order_in_case[:3]) == [1, 2, 3]
    meta, sig, ma, drop = D.load_runs(p, exclude={}, return_all=True); rep = D.validate(ma, drop, sig); assert not rep[rep.check == "runs"].ok.iloc[0]
    with pytest.raises(ValueError): D.require_documented(rep)                       # a file that is not the documented dataset must stop the experiment

def test_zip_extraction_is_safe(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "RAW", tmp_path / "raw"); monkeypatch.setattr(D, "DATA", tmp_path)
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f: f.writestr("../escape.mat", b"x")
    with pytest.raises(AssertionError): D.extract(z)
    z2 = tmp_path / "ok.zip"
    with zipfile.ZipFile(z2, "w") as f: f.writestr("mill.mat", b"x"); f.writestr("run.exe", b"x")
    assert D.extract(z2).name == "mill.mat" and not (tmp_path / "raw" / "run.exe").exists() and (tmp_path / "mill_zip.sha256").exists()
    with pytest.raises(FileNotFoundError): D.extract(tmp_path / "missing.zip")

def _mat(path, lengths, vb_missing=()):
    n = len(lengths); rng = np.random.default_rng(0); dt = [(k, "O") for k in D.META + D.CHANNELS]; arr = np.empty((1, n), dtype=dt)
    for i in range(n):
        for k in D.META: arr[0, i][k] = float(i // 3 + 1) if k == "case" else (float(i % 3 + 1) if k == "run" else (np.array([]) if (k == "VB" and i in vb_missing) else 0.1 * (i + 1)))
        for c in D.CHANNELS: arr[0, i][c] = rng.normal(size=(lengths[i], 1))
    savemat(str(path), {"mill": arr})

def test_only_approved_run_is_excluded_and_positions_do_not_shift(tmp_path):
    p = tmp_path / "m.mat"; L9 = [9000] * 6; L9[3] = 15360; _mat(p, L9, vb_missing=(3,))           # case 2, run 1 is the odd one
    with pytest.raises(ValueError, match="not an approved exclusion"): D.load_runs(p)                  # not on the approved list -> must stop, never silently dropped
    meta, sig, ma, drop = D.load_runs(p, exclude={(2, 1): "test"}, return_all=True)
    assert len(ma) == 6 and len(meta) == 5 and sig.shape == (5, 6, 9000) and drop.sum() == 1 and (2, 1) not in set(zip(meta.case, meta.run))
    assert ma.order_in_case.tolist() == [1, 2, 3, 1, 2, 3] and meta[meta.case == 2].order_in_case.tolist() == [2, 3]   # positions computed on the full file
    p2 = tmp_path / "m2.mat"; _mat(p2, [9000] * 6)
    with pytest.raises(ValueError, match="not found"): D.load_runs(p2, exclude={(2, 1): "test"})      # approved exclusion that does not apply is reported, not ignored
    rep = D.validate(ma, drop, sig); assert rep[rep.check.str.startswith("EXCLUDED")].shape[0] == 1

def test_excluded_run_could_not_have_entered_any_fit_or_evaluation():
    """A run without VB is neither 'healthy' (fit set of the unsupervised models) nor 'usable' (labelled fit set of RF / evaluation), so excluding it changes no fit, threshold or metric."""
    meta = pd.DataFrame({"case": [1, 1, 2], "run": [1, 2, 1], "VB": [0.1, np.nan, np.nan], "DOC": 1.5, "feed": .5, "material": 1})
    assert L.healthy(meta).tolist() == [True, False, False] and L.usable(meta).tolist() == [True, False, False]

@pytest.mark.skipif(not (D.DATA / "mill.zip").exists(), reason="mill.zip not provided yet")
def test_real_dataset_matches_documented_structure():
    meta, sig = D.load(); ma, = [D.load_runs(D.extract(), return_all=True)[2]]
    assert len(ma) == 167 and ma.case.nunique() == 16 and len(meta) == 166 and sig.shape[1:] == (6, 9000) and np.isfinite(sig).all()
    assert (ma.n_samples != 9000).sum() == 1 and ma[ma.n_samples != 9000][["case", "run"]].values.tolist() == [[12, 1]]
    assert ma.VB.isna().sum() == 21 and meta.VB.notna().sum() == 146 and meta.VB.isna().sum() == 20
    ex = ma[(ma.case == 12) & (ma.run == 1)].iloc[0]; assert np.isnan(ex.VB) and not L.healthy(ma[(ma.case == 12) & (ma.run == 1)]).any() and not L.usable(ma[(ma.case == 12) & (ma.run == 1)]).any()
