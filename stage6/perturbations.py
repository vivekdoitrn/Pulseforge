"""Phase 2 corruption generators. Pure functions: they take a COPY of raw-sensor test rows and return a new corrupted DataFrame.

Rules (unit-tested in tests/test_stage6_phase2.py):
  * The original dataset file and the in-memory DEV table are never modified (inputs are copied; the result is a new object).
  * Only TEST rows of a fold are corrupted. Models are always fitted on CLEAN training rows (a deployment-style question:
    "what happens when the sensors in operation misbehave but the model was trained on good data?").
  * Corruption is applied to the five RAW sensors; the derived features (TempDiff, Power, Strain) are then recomputed from the corrupted
    raw values by the unchanged Stage 5 feature code, so derived features stay consistent with what the sensors "said".
  * Noise size, bias size and the fill value use statistics of the fold's CLEAN TRAINING NORMAL rows (`ref`), never the test rows or labels.
  * Missing values are filled with the training-normal median of that sensor (models cannot take NaN). This is a simple imputation and is
    one assumption of the experiment, not a claim about best practice.
  * Only physical lower bounds are enforced: RotSpeed, Torque, ToolWear are clipped at 0.
  * Every random scenario takes an explicit seed, so every corrupted copy is exactly reproducible (the manifest stores a hash of each).
"""
from __future__ import annotations
import hashlib
import numpy as np, pandas as pd
from src import features as F

SENSORS = F.ORIGINAL                                   # AirTemp, ProcessTemp, RotSpeed, Torque, ToolWear
NONNEG = ["RotSpeed", "Torque", "ToolWear"]

def reference(train_normal: pd.DataFrame) -> dict:
    """Median and SD of every raw sensor over the clean training NORMAL rows of a fold."""
    t = train_normal[SENSORS]; return {"median": t.median().to_dict(), "sd": t.std(ddof=0).to_dict()}

def _finish(df: pd.DataFrame) -> pd.DataFrame:
    for c in NONNEG: df[c] = df[c].clip(lower=0.0)
    return df

def noise(raw: pd.DataFrame, ref: dict, sd_frac: float, seed: int, sensors=SENSORS) -> pd.DataFrame:
    """Add independent Gaussian noise with SD = sd_frac * (training-normal SD of that sensor)."""
    out = raw[SENSORS].copy(); rng = np.random.default_rng(seed)
    for c in SENSORS:                                   # draw for every sensor (fixed stream) so the stream does not depend on `sensors`
        z = rng.standard_normal(len(out))
        if c in sensors: out[c] = out[c].to_numpy() + sd_frac * ref["sd"][c] * z
    return _finish(out)

def missing_random(raw: pd.DataFrame, ref: dict, rate: float, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Each sensor cell is removed independently with probability `rate`, then filled with the training-normal median.
    Returns the filled table and the boolean mask of removed cells (rows x 5)."""
    out = raw[SENSORS].copy(); rng = np.random.default_rng(seed); mask = rng.random(out.shape) < rate
    for j, c in enumerate(SENSORS): out.loc[mask[:, j], c] = ref["median"][c]
    return _finish(out), mask

def sensor_missing(raw: pd.DataFrame, ref: dict, sensor: str) -> pd.DataFrame:
    """One sensor is entirely unavailable (or stuck at its normal median): every value replaced by the training-normal median."""
    out = raw[SENSORS].copy(); out[sensor] = ref["median"][sensor]; return _finish(out)

def bias(raw: pd.DataFrame, ref: dict, sensor: str, k_sd: float) -> pd.DataFrame:
    """Constant offset of k_sd training-normal SDs added to one sensor (calibration offset / drift snapshot)."""
    out = raw[SENSORS].copy(); out[sensor] = out[sensor] + k_sd * ref["sd"][sensor]; return _finish(out)

def gain(raw: pd.DataFrame, sensor: str, factor: float) -> pd.DataFrame:
    """One sensor reads `factor` times the true value (gain / scaling error)."""
    out = raw[SENSORS].copy(); out[sensor] = out[sensor] * factor; return _finish(out)

def tilt_weights(raw: pd.DataFrame, ref: dict, sensor: str, beta: float) -> np.ndarray:
    """Covariate-shift sampling weights w ~ exp(beta * z), z = (value - train-normal mean-like median) / SD. Normalised to sum to 1."""
    z = (raw[sensor].to_numpy() - ref["median"][sensor]) / ref["sd"][sensor]; w = np.exp(beta * z); return w / w.sum()

def type_weights(types: np.ndarray, factor: float) -> np.ndarray:
    w = np.where(np.asarray(types) == "H", factor, 1.0); return w / w.sum()

def digest(df_or_arr) -> str:
    a = np.ascontiguousarray(np.asarray(df_or_arr, float)); return hashlib.sha256(a.tobytes()).hexdigest()[:16]

# ------------------------------------------------------------------ scenario registry (declared before any result was seen)
NOISE_LEVELS = [0.1, 0.25, 0.5, 1.0]; MISSING_RATES = [0.01, 0.05, 0.10, 0.20]; SEEDS_FULL = [0, 1, 2, 3, 4]; SEEDS_RRCF = [0, 1, 2]
BIAS_SD = 1.0; GAIN = 1.10
RRCF_SENSORS = ["RotSpeed", "Torque", "ToolWear"]                       # declared in advance: the three sensors shared by every model input set
RRCF_NOISE = [0.25, 1.0]; RRCF_MISSING = [0.05, 0.20]

def scenarios(model: str) -> list[dict]:
    """Scenario list for one model. IF/EIF/RF get the full list; RRCF (slow) gets the reduced, pre-declared subset."""
    red = model == "rrcf"; seeds = SEEDS_RRCF if red else SEEDS_FULL; sens = RRCF_SENSORS if red else SENSORS; out = []
    for lv in (RRCF_NOISE if red else NOISE_LEVELS):
        out += [dict(family="noise", name=f"noise_{lv}", level=lv, seed=s) for s in seeds]
    for r in (RRCF_MISSING if red else MISSING_RATES):
        out += [dict(family="missing_random", name=f"missing_{r}", level=r, seed=s) for s in seeds]
    out += [dict(family="missing_sensor", name=f"sensor_missing_{c}", level=c, seed=-1) for c in sens]
    out += [dict(family="bias", name=f"bias_{c}_+{BIAS_SD}sd", level=c, seed=-1) for c in sens]
    out += [dict(family="gain", name=f"gain_{c}_x{GAIN}", level=c, seed=-1) for c in sens]
    return out

def apply(raw: pd.DataFrame, ref: dict, sc: dict) -> pd.DataFrame:
    f = sc["family"]
    if f == "noise": return noise(raw, ref, sc["level"], 1000 + sc["seed"])
    if f == "missing_random": return missing_random(raw, ref, sc["level"], 2000 + sc["seed"])[0]
    if f == "missing_sensor": return sensor_missing(raw, ref, sc["level"])
    if f == "bias": return bias(raw, ref, sc["level"], BIAS_SD)
    if f == "gain": return gain(raw, sc["level"], GAIN)
    raise KeyError(f)
