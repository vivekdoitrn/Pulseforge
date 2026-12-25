"""Shared plumbing for PulseForge.

This file holds everything the four models have in common, and nothing else:

  * loading the AI4I 2020 dataset (with clear errors if it is wrong),
  * the ONE train/test split that every model uses,
  * picking a decision threshold WITHOUT looking at the test set,
  * metric calculation and file writing.

It contains no model code and it imports no model module. The models (Isolation Forest,
Extended Isolation Forest, Robust Random Cut Forest, Random Forest) each import this file,
but never each other, so none of them can use another model's predictions.

How the test set is protected
-----------------------------
* The test rows (30 %) are set aside once, in `make_split`.
* Everything that is learned (the model, the scaler, the decision threshold) is learned from the
  70 % training rows only. The threshold is chosen from 5-fold cross-validated ("out-of-fold")
  scores on the training rows.
* `y_test` is read only at the very end, to compute the final metrics.
"""
from __future__ import annotations

import datetime as dt
import json
import uuid
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Settings shared by all models
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "dataset_ai4.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5

# Original CSV column name -> short name used inside the project.
# Columns are picked BY NAME (Stage 1 renamed them by position, which breaks silently).
SENSOR_COLUMNS = {
    "Air temperature [K]": "AirTemp",
    "Process temperature [K]": "ProcessTemp",
    "Rotational speed [rpm]": "RotSpeed",
    "Torque [Nm]": "Torque",
    "Tool wear [min]": "ToolWear",
}
FEATURES = list(SENSOR_COLUMNS.values())  # the five original sensor features, nothing else
LABEL_COLUMN = "Machine failure"
ID_COLUMNS = ["UDI", "Product ID"]

# File names written for each model (used for cleaning up stale files before a run).
MODEL_KEYS = ("if", "eif", "rrcf", "rf")


class PulseForgeError(RuntimeError):
    """A problem we can explain to the user in one sentence."""


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the dataset and return a clean table indexed by `row_index`.

    `row_index` is the 0-based position of the row in the original CSV. Only the five sensor
    columns, the two identifiers and the failure label are kept. The five failure-type columns
    (TWF, HDF, PWF, OSF, RNF) are dropped on purpose: they describe the answer and would leak it.
    """
    path = Path(path)
    if not path.exists():
        raise PulseForgeError(f"Dataset not found: {path}")
    raw = pd.read_csv(path)

    needed = list(SENSOR_COLUMNS) + ID_COLUMNS + [LABEL_COLUMN]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise PulseForgeError(
            f"Dataset {path.name} is missing expected column(s): {missing}. Found: {list(raw.columns)}"
        )

    df = pd.DataFrame(
        {
            "row_index": np.arange(len(raw)),
            "UDI": raw["UDI"].to_numpy(),
            "Product_ID": raw["Product ID"].to_numpy(),
        }
    )
    for original, short in SENSOR_COLUMNS.items():
        df[short] = raw[original].astype(float).to_numpy()
    df["actual_failure"] = raw[LABEL_COLUMN].astype(int).to_numpy()

    if df[FEATURES].isna().any().any() or not set(df["actual_failure"]) <= {0, 1}:
        raise PulseForgeError("Dataset has missing sensor values or labels other than 0/1.")
    if not df["UDI"].is_unique:
        raise PulseForgeError("Dataset column UDI is not unique, so it cannot identify rows.")
    return df.set_index("row_index", drop=False)


@dataclass
class DataSplit:
    """One train/test split, shared by every model. All tables are indexed by `row_index`."""

    df: pd.DataFrame
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series  # only used for the FINAL metrics

    @property
    def train_index(self) -> np.ndarray:
        return self.X_train.index.to_numpy()

    @property
    def test_index(self) -> np.ndarray:
        return self.X_test.index.to_numpy()


def make_split(df: pd.DataFrame | None = None) -> DataSplit:
    """70 % train / 30 % test, stratified on the failure label, fixed seed.

    This is the same split Stage 1 used (verified: same 3,000 test rows).
    """
    if df is None:
        df = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["actual_failure"], test_size=TEST_SIZE, stratify=df["actual_failure"],
        random_state=RANDOM_STATE,
    )
    return DataSplit(df=df, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)


def with_feature_set(split: DataSplit, feature_set: str) -> DataSplit:
    """Same rows, same labels, same train/test split - only the model-input columns change (Stage 5).

    Engineered columns are row-wise formulas of the five sensors (src/features.py); no label, flag or Type column is used,
    so building them for train and test rows separately is leakage-free. Scalers are still fitted on normal training rows only.
    """
    from src.features import build
    return DataSplit(df=split.df, X_train=build(split.df.loc[split.X_train.index], feature_set), y_train=split.y_train,
                     X_test=build(split.df.loc[split.X_test.index], feature_set), y_test=split.y_test)


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------------
# Threshold selection (training data only) and metrics
# ---------------------------------------------------------------------------
def select_threshold_max_f1(y_true, score) -> tuple[float, float]:
    """Return (threshold, F1) with the best F1 on the given scores. A row is flagged if score >= threshold.

    Call this ONLY with training-set (cross-validated) scores, never with test scores.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def binary_metrics(y_true, y_pred, score) -> dict:
    """Confusion matrix, precision, recall, F1, ROC-AUC and PR-AUC for 0/1 predictions plus raw scores."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "n_rows": int(len(y_true)),
        "n_actual_failures": int(y_true.sum()),
        "n_flagged": int(y_pred.sum()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": float(roc_auc_score(y_true, score)),
        "pr_auc": float(average_precision_score(y_true, score)),
        "failure_rate": float(y_true.mean()),  # precision of flagging rows at random / PR-AUC baseline
    }


# ---------------------------------------------------------------------------
# The generic runner for the three unsupervised anomaly detectors
# ---------------------------------------------------------------------------
def scale_on_normal(normal: np.ndarray, query: np.ndarray, kind: str = "standard") -> tuple[np.ndarray, np.ndarray]:
    """Fit a scaler on the normal training rows only, then scale both arrays.

    kind="standard" (default, used by every Stage 2/3 run) or "robust" (median/IQR; Stage 4 option).
    """
    if kind == "standard":
        scaler = StandardScaler().fit(normal)
    elif kind == "robust":
        from sklearn.preprocessing import RobustScaler
        scaler = RobustScaler().fit(normal)
    elif kind == "quantile":      # Stage 5: rank-based, maps each feature to a normal shape (fitted on normal rows only)
        from sklearn.preprocessing import QuantileTransformer
        scaler = QuantileTransformer(n_quantiles=min(1000, len(normal)), output_distribution="normal", random_state=RANDOM_STATE).fit(normal)
    elif kind == "yeojohnson":    # Stage 5: power transform + standardisation (fitted on normal rows only)
        from sklearn.preprocessing import PowerTransformer
        scaler = PowerTransformer(method="yeo-johnson", standardize=True).fit(normal)
    elif kind == "none":          # Stage 5: no scaling (for axis-parallel trees this changes little)
        return np.asarray(normal, float), np.asarray(query, float)
    else:
        raise PulseForgeError(f"Unknown scaler kind: {kind!r}")
    return scaler.transform(normal), scaler.transform(query)


def run_anomaly_model(*, key: str, display_name: str, algorithm: str, library: str,
                      params: dict, score_fn, split: DataSplit, output_dir: Path,
                      run_id: str, notes: list[str] | None = None) -> dict:
    """Train/score/evaluate one anomaly detector and write its own output files.

    `score_fn(normal_rows, query_rows) -> scores` is supplied by the model module. It receives
    ONLY normal (non-failure) training rows to learn from and the rows to score. It never
    receives labels, so it cannot use them. A HIGHER score always means MORE anomalous.

    Steps:
      1. Threshold: 5-fold CV on the training rows. In every fold the model learns from the normal
         rows of the 4 training folds and scores the held-out fold. The pooled out-of-fold scores
         pick the threshold with the best F1. No test row is involved.
      2. Final model: learns from ALL normal training rows, scores the test rows.
      3. Rows with score >= threshold are flagged (1 = anomaly). Metrics use the test labels once.
    """
    import time

    started = time.time()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    remove_stale_outputs(output_dir, key)

    X_train, y_train = split.X_train, split.y_train
    oof_scores = np.full(len(X_train), np.nan)
    for fit_pos, val_pos in cv_splitter().split(X_train, y_train):
        normal = X_train.iloc[fit_pos][y_train.iloc[fit_pos].to_numpy() == 0].to_numpy()
        oof_scores[val_pos] = score_fn(normal, X_train.iloc[val_pos].to_numpy())
    _require_usable_scores(oof_scores, f"{display_name} cross-validation")

    threshold, selection_f1 = select_threshold_max_f1(y_train, oof_scores)
    selection_pred = (oof_scores >= threshold).astype(int)

    normal_train = X_train[y_train.to_numpy() == 0].to_numpy()
    test_scores = score_fn(normal_train, split.X_test.to_numpy())
    _require_usable_scores(test_scores, f"{display_name} test scoring")
    test_pred = (test_scores >= threshold).astype(int)

    test_metrics = binary_metrics(split.y_test, test_pred, test_scores)
    selection_metrics = binary_metrics(y_train, selection_pred, oof_scores)

    results = pd.DataFrame(
        {
            "row_index": split.test_index,
            "UDI": split.df.loc[split.test_index, "UDI"].to_numpy(),
            "actual_failure": split.y_test.to_numpy(),
            f"{key}_score": test_scores,
            f"{key}_prediction": test_pred,
        }
    )
    results.to_csv(output_dir / f"{key}_results.csv", index=False)

    info = {
        "model_key": key,
        "model": display_name,
        "task": "anomaly detection",
        "algorithm": algorithm,
        "library": library,
        "run_id": run_id,
        "params": params,
        "trained_on": "normal (non-failure) training rows only; failure labels are not seen by the model",
        "scaling": "StandardScaler fitted on the normal training rows used for fitting (inside each CV fold too)",
        "score_meaning": "higher score = more anomalous",
        "prediction_meaning": "1 = flagged as anomalous (score >= threshold), 0 = not flagged",
        "threshold": {
            "value": threshold,
            "method": f"best F1 on pooled {CV_FOLDS}-fold out-of-fold scores of the TRAINING rows (test set not used)",
            "selection_metrics_optimistic": selection_metrics,
        },
        "n_train_rows": int(len(X_train)),
        "n_train_normal_rows": int(len(normal_train)),
        "n_test_rows": int(len(split.X_test)),
        "test_metrics": test_metrics,
        "notes": notes or [],
        "seconds": round(time.time() - started, 1),
        "versions": package_versions(),
    }
    write_json(output_dir / f"{key}_metrics.json", info)
    return {"status": "ok", "metrics": info}


def _require_usable_scores(scores: np.ndarray, where: str) -> None:
    """Refuse constant or non-finite scores. (Stage 1's RRCF silently scored every row 0.)"""
    if not np.isfinite(scores).all():
        raise PulseForgeError(f"{where}: some scores are NaN or infinite.")
    if np.unique(scores).size < 2:
        raise PulseForgeError(f"{where}: all scores are identical, the detector is not scoring anything.")


# ---------------------------------------------------------------------------
# Files and bookkeeping
# ---------------------------------------------------------------------------
def remove_stale_outputs(output_dir: Path, key: str) -> None:
    """Delete this model's old output files, so a failed run can never leave old results behind."""
    for path in Path(output_dir).glob(f"{key}_*"):
        if path.is_file():
            path.unlink()


def write_json(path: Path, obj) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"Cannot write {type(o)} to JSON")

    Path(path).write_text(json.dumps(obj, indent=2, default=default), encoding="utf-8")


def new_run_id() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]


def package_versions() -> dict:
    out = {}
    for name in ("numpy", "pandas", "scikit-learn", "isotree", "rrcf", "shap", "joblib"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out
