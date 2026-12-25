"""NASA Milling feature extraction: one feature row per run, computed from that run's own 6 signals only (no statistics are shared across runs, so nothing can leak between cases).
Per channel (250 Hz, whole run): mean, std, rms, peak (max |x|), peak-to-peak, skewness, excess kurtosis, crest factor (peak/rms), spectral centroid, and the share of spectral
energy in four bands (0-10, 10-30, 30-60, 60-125 Hz) of the mean-removed signal. 13 features x 6 channels = 78. These are generic condition-monitoring statistics chosen in advance;
no feature selection was done. Completely separate from the AI4I features (src/features.py)."""
import numpy as np, pandas as pd
from scipy import stats
FS = 250.0; BANDS = [(0, 10), (10, 30), (30, 60), (60, 125.01)]; NAMES = ["mean", "std", "rms", "peak", "ptp", "skew", "kurt", "crest", "centroid_hz", "band0_10", "band10_30", "band30_60", "band60_125"]

def channel_features(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float); mu = x.mean(); xc = x - mu; rms = float(np.sqrt(np.mean(x ** 2))); peak = float(np.max(np.abs(x)))
    spec = np.abs(np.fft.rfft(xc)) ** 2; f = np.fft.rfftfreq(len(x), 1 / FS); tot = spec.sum()
    cent = float((f * spec).sum() / tot) if tot > 0 else 0.0; bands = [float(spec[(f >= a) & (f < b)].sum() / tot) if tot > 0 else 0.0 for a, b in BANDS]
    sd = float(xc.std())
    return np.array([mu, sd, rms, peak, float(x.max() - x.min()), float(stats.skew(x)) if sd > 0 else 0.0, float(stats.kurtosis(x)) if sd > 0 else 0.0, peak / rms if rms > 0 else 0.0, cent, *bands])

def run_features(sig_run: np.ndarray, channels) -> pd.Series:
    vals = {}
    for ch, x in zip(channels, sig_run):
        for n, v in zip(NAMES, channel_features(x)): vals[f"{ch}_{n}"] = v
    return pd.Series(vals)

def build(sig: np.ndarray, channels) -> pd.DataFrame:
    """sig: [runs, channels, samples] -> DataFrame [runs, 13*channels]."""
    return pd.DataFrame([run_features(s, channels) for s in sig])
