"""NASA Milling (UC Berkeley BEST Lab, Agogino & Goebel 2007; NASA Ames Prognostics Data Repository) - loading and validation.
Completely separate from AI4I. Raw files live in stage6/data/nasa_milling/ (mill.zip as supplied by the user, extracted .mat beside it); they are never modified.
The zip is untrusted input: only .mat/.txt/.pdf/.csv members with safe relative names are extracted, with a size cap, and the SHA-256 of the zip is recorded.
Documented structure checked by validate(): 167 runs, 16 cases, 6 channels (smcAC, smcDC, vib_table, vib_spindle, AE_table, AE_spindle), 9,000 samples per channel at 250 Hz,
flank wear VB measured for most but not all runs. Any deviation is reported, and a different number of runs or cases stops the experiment (it would not be the documented dataset).
Usage: python -m stage6.phase3.nasa.data   (extract + validate; needs stage6/data/nasa_milling/mill.zip)"""
from __future__ import annotations
import hashlib, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "stage6" / "data" / "nasa_milling"; RAW = DATA / "raw"; RES = ROOT / "stage6" / "results" / "phase3" / "nasa"
CHANNELS = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]; META = ["case", "run", "VB", "time", "DOC", "feed", "material"]
EXPECT = {"runs": 167, "cases": 16, "channels": 6, "samples": 9000}; ALLOWED = {".mat", ".txt", ".pdf", ".csv", ".htm", ".html"}; MAX_BYTES = 2_000_000_000

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def extract(zip_path: Path | None = None) -> Path:
    """Safe extraction of mill.zip into stage6/data/nasa_milling/raw/. Returns the path of the .mat file."""
    zip_path = zip_path or DATA / "mill.zip"
    if not zip_path.exists(): raise FileNotFoundError(f"{zip_path} not found: the NASA experiments wait for the user to provide mill.zip")
    RAW.mkdir(parents=True, exist_ok=True); (DATA / "mill_zip.sha256").write_text(sha256(zip_path) + "  " + zip_path.name + "\n")
    with zipfile.ZipFile(zip_path) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]; total = sum(i.file_size for i in infos); assert total <= MAX_BYTES, "archive too large"
        for i in infos:
            name = Path(i.filename); assert not name.is_absolute() and ".." not in name.parts, f"unsafe path in archive: {i.filename}"
            if name.suffix.lower() not in ALLOWED: continue
            target = RAW / name.name
            if not target.exists(): target.write_bytes(z.read(i))
    mats = sorted(RAW.glob("*.mat")); assert mats, "no .mat file found in mill.zip"; return next((m for m in mats if m.stem.lower() == "mill"), mats[0])

def _scalar(v):
    a = np.asarray(v); return float(a.reshape(-1)[0]) if a.size else float("nan")

# The only run excluded from the experiments (approved by the user): it is the single run whose signals are not 9,000 samples long, and its VB was not measured anyway.
EXCLUDED = {(12, 1): "signals have 15,360 samples per channel instead of the documented 9,000 (all other runs: 9,000); VB also not measured"}

def load_runs(mat_path: Path, exclude: dict | None = None, return_all: bool = False):
    """Returns (meta DataFrame, signals [runs, channels, samples]) for the structurally valid runs. A missing VB stays NaN (never filled in).
    A run is dropped ONLY if it is listed in `exclude` (default EXCLUDED) AND its length really differs; any other run with a different length raises an error (no silent exclusions).
    `order_in_case` is computed on ALL runs of the file before dropping, so the exclusion does not shift run positions of other runs.
    return_all=True also returns (meta_all, lengths) describing the raw file for the validation table."""
    exclude = EXCLUDED if exclude is None else exclude
    m = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False); key = "mill" if "mill" in m else [k for k in m if not k.startswith("__")][0]; arr = np.atleast_1d(m[key]); rows, sigs, lens = [], [], []
    for r in arr:
        rows.append({k: _scalar(getattr(r, k)) for k in META}); s = np.stack([np.asarray(getattr(r, c), float).reshape(-1) for c in CHANNELS]) if len({np.asarray(getattr(r, c)).size for c in CHANNELS}) == 1 else None
        if s is None: raise ValueError(f"channels of run {rows[-1]['case']}/{rows[-1]['run']} have different lengths")
        sigs.append(s); lens.append(s.shape[1])
    meta = pd.DataFrame(rows); lens = np.array(lens)
    meta["case"] = meta["case"].astype(int); meta["run"] = meta["run"].astype(int); meta["material"] = meta["material"].astype(int)
    meta["order_in_case"] = meta.groupby("case")["run"].rank(method="first").astype(int)       # position of the run within its case (1, 2, 3...), on the full file
    meta["n_samples"] = lens; target = EXPECT["samples"]; drop = np.zeros(len(meta), bool)
    for i, (c, r, n) in enumerate(zip(meta.case, meta.run, lens)):
        if n != target:
            if (c, r) not in exclude: raise ValueError(f"run case {c} run {r} has {n} samples (documented {target}) and is not an approved exclusion")
            drop[i] = True
    for (c, r) in exclude:                                                                   # an approved exclusion that does not apply is also reported
        if not ((meta.case == c) & (meta.run == r) & drop).any(): raise ValueError(f"approved exclusion (case {c}, run {r}) not found with a deviating length")
    keep = np.flatnonzero(~drop); sig = np.stack([sigs[i] for i in keep]); out = meta.iloc[keep].reset_index(drop=True)
    return (out, sig, meta, drop) if return_all else (out, sig)

def validate(meta_all: pd.DataFrame, drop: np.ndarray, sig: np.ndarray) -> pd.DataFrame:
    """Validation table. `meta_all` = every run in the file, `drop` = approved exclusions, `sig` = signals of the kept runs."""
    keep = meta_all[~drop]
    got = {"runs": len(meta_all), "cases": int(meta_all.case.nunique()), "channels": sig.shape[1], "samples": int(meta_all.n_samples.mode().iloc[0])}
    rows = [{"check": k, "documented": EXPECT[k], "found": got[k], "ok": got[k] == EXPECT[k]} for k in EXPECT]
    for i in np.flatnonzero(drop):
        r = meta_all.iloc[i]; rows.append({"check": f"EXCLUDED run case {int(r.case)} run {int(r.run)}", "documented": f"{EXPECT['samples']} samples", "found": f"{int(r.n_samples)} samples", "ok": None, "note": EXCLUDED.get((int(r.case), int(r.run)), "")})
    rows += [{"check": "structurally valid runs (kept)", "documented": EXPECT["runs"] - int(drop.sum()), "found": len(keep), "ok": len(keep) == EXPECT["runs"] - int(drop.sum())},
             {"check": "runs without VB in the whole file", "documented": "21 (dataset description; unverified)", "found": int(meta_all.VB.isna().sum()), "ok": None},
             {"check": "runs without VB among kept runs", "documented": "", "found": int(keep.VB.isna().sum()), "ok": None},
             {"check": "kept runs with measured VB (usable for evaluation)", "documented": "", "found": int(keep.VB.notna().sum()), "ok": None},
             {"check": "NaN/inf values in kept signals", "documented": 0, "found": int((~np.isfinite(sig)).sum()), "ok": bool(np.isfinite(sig).all())},
             {"check": "negative or non-finite VB values", "documented": 0, "found": int(((keep.VB < 0) | np.isinf(keep.VB)).sum()), "ok": bool(~((keep.VB < 0) | np.isinf(keep.VB)).any())},
             {"check": "INFO: VB exactly 0.00 mm (first runs with a new tool; kept, labelled healthy; Readme does not say whether 0.00 is measured or nominal)", "documented": "", "found": int((keep.VB == 0).sum()), "ok": None},
             {"check": "INFO: VB > 1.0 mm (beyond the usual wear limit; kept, labelled worn)", "documented": "", "found": int((keep.VB > 1.0).sum()), "ok": None},
             {"check": "runs with constant (zero-variance) channel", "documented": 0, "found": int((sig.std(axis=2) == 0).any(axis=1).sum()), "ok": bool(not (sig.std(axis=2) == 0).any())},
             {"check": "materials present", "documented": "1 (cast iron), 2 (steel)", "found": ",".join(map(str, sorted(meta_all.material.unique()))), "ok": None}]
    return pd.DataFrame(rows)

def require_documented(report: pd.DataFrame):
    bad = report[(report.check.isin(["runs", "cases", "channels", "samples", "structurally valid runs (kept)", "negative or non-finite VB values"])) & (report.ok == False)]
    if len(bad): raise ValueError("file does not match the documented NASA Milling structure:\n" + bad.to_string(index=False))

def load(mat_path: Path | None = None):
    """Extract (if needed), load, validate. Writes nasa_data_validation.csv."""
    mat_path = mat_path or extract(); meta, sig, meta_all, drop = load_runs(mat_path, return_all=True); rep = validate(meta_all, drop, sig); RES.mkdir(parents=True, exist_ok=True); rep.to_csv(RES / "nasa_data_validation.csv", index=False); require_documented(rep); return meta, sig

if __name__ == "__main__":
    meta, sig = load(); print(pd.read_csv(RES / "nasa_data_validation.csv").to_string(index=False))
