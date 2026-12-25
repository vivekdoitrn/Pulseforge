"""PulseForge central orchestrator.

    python run_pipeline.py                      # runs ALL FOUR models (default)
    python run_pipeline.py --models if rf       # run only some models
    python run_pipeline.py --check              # only check the data file and packages
    python run_pipeline.py --output-dir DIR     # write somewhere other than outputs/

The four models are independent: Isolation Forest (if), Extended Isolation Forest (eif),
Robust Random Cut Forest (rrcf) and Random Forest (rf). Each one trains and predicts on its own
and writes its own files. This script only (1) runs them, (2) collects their files into
outputs/consolidated_results.csv, model_comparison.csv and run_summary.json. It never combines the
predictions into one final decision.

If a package is missing or a model fails, that model is reported as FAILED, its columns stay empty
(never 0), the other models still run, and the exit code is 1.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))  # lets "src.<name>" be imported from any directory

import numpy as np  # noqa: E402  (numpy/pandas are needed by every model)
import pandas as pd  # noqa: E402

from src import common  # noqa: E402

# import name -> name you give to pip
PIP_NAMES = {
    "numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn", "joblib": "joblib",
    "isotree": "isotree", "rrcf": "rrcf", "pkg_resources": "setuptools<81", "shap": "shap", "streamlit": "streamlit", "plotly": "plotly",
}

MODELS = {
    "if": {"module": "src.anomaly_model_if", "label": "Isolation Forest (IF)",
           "task": "anomaly detection", "packages": ["sklearn"]},
    "eif": {"module": "src.anomaly_model_eif", "label": "Extended Isolation Forest (EIF)",
            "task": "anomaly detection", "packages": ["sklearn", "isotree"]},
    "rrcf": {"module": "src.anomaly_model_rrcf", "label": "Robust Random Cut Forest (RRCF)",
             "task": "anomaly detection", "packages": ["sklearn", "rrcf", "joblib", "pkg_resources"]},
    "rf": {"module": "src.failure_model_rf", "label": "Random Forest (RF) + SHAP",
           "task": "failure classification", "packages": ["sklearn", "shap"]},
}
ORDER = ["if", "eif", "rrcf", "rf"]
DASHBOARD_PACKAGES = ["streamlit", "plotly"]
LEGACY_OUTPUTS = ["results.csv", "results_eif.csv", "results_rrcf_safe.csv", "results_rrcf_only.csv",
                  "shap_values.csv"]

# columns each model contributes to the consolidated file: (score column, prediction column)
MODEL_COLUMNS = {"if": ("if_score", "if_prediction"), "eif": ("eif_score", "eif_prediction"),
                 "rrcf": ("rrcf_score", "rrcf_prediction"), "rf": ("rf_probability", "rf_prediction")}


def pip_args(names):
    return " ".join(f'"{n}"' if "<" in n else n for n in names)


def missing_packages(import_names):
    return [PIP_NAMES[n] for n in import_names if importlib.util.find_spec(n) is None]


def check(selected) -> bool:
    ok = True
    if common.DATASET_PATH.exists():
        print(f"[ok]      dataset found: {common.DATASET_PATH.relative_to(PROJECT_ROOT)}")
    else:
        print(f"[MISSING] dataset: {common.DATASET_PATH.relative_to(PROJECT_ROOT)}")
        ok = False
    groups = [(MODELS[k]["label"], MODELS[k]["packages"]) for k in selected]
    groups.append(("dashboard", DASHBOARD_PACKAGES))
    for label, pkgs in groups:
        bad = []
        for name in pkgs:  # a real import, so a broken install is also caught
            try:
                importlib.import_module(name)
            except Exception as exc:
                bad.append((name, exc))
        if bad:
            ok = False
            print(f"[MISSING] {label}: pip install {pip_args([PIP_NAMES[n] for n, _ in bad])}  "
                  f"({'; '.join(f'{n}: {type(e).__name__}: {e}' for n, e in bad)})")
        else:
            print(f"[ok]      packages for: {label}")
    return ok


def run_one(key, split, out_dir, run_id) -> dict:
    """Run one model; never raises. Returns {'status','seconds','error'?}."""
    info = MODELS[key]
    started = time.time()
    missing = missing_packages(info["packages"])
    if missing:
        msg = f"missing package(s): {', '.join(missing)}. Run: pip install {pip_args(missing)}"
        common.remove_stale_outputs(out_dir, key)
        return {"status": "failed", "error": msg, "seconds": 0.0}
    try:
        result = importlib.import_module(info["module"]).run(split=split, output_dir=out_dir, run_id=run_id)
        return {"status": result["status"], "seconds": round(time.time() - started, 1),
                **({"error": result["error"]} if "error" in result else {})}
    except Exception as exc:
        traceback.print_exc()
        common.remove_stale_outputs(out_dir, key)
        hint = ""
        if isinstance(exc, ModuleNotFoundError) and exc.name:
            hint = f" (install it with: pip install {pip_args([PIP_NAMES.get(exc.name, exc.name)])})"
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}{hint}",
                "seconds": round(time.time() - started, 1)}


def consolidate(split, statuses, out_dir) -> pd.DataFrame:
    """Merge each model's own result file into one table, aligned on row_index.

    Rows without a prediction (training rows, or a model that did not run) stay EMPTY (NaN).
    They are never filled with 0, because 0 would mean "predicted normal".
    """
    base = split.df[["row_index", "UDI", "Product_ID", *common.FEATURES, "actual_failure"]].copy()
    base.insert(3, "split", np.where(base["row_index"].isin(split.test_index), "test", "train"))
    test_rows = set(split.test_index.tolist())

    for key in ORDER:
        score_col, pred_col = MODEL_COLUMNS[key]
        base[score_col] = np.nan
        base[pred_col] = pd.array([pd.NA] * len(base), dtype="Int64")
        if statuses[key]["status"] not in ("ok", "partial"):
            continue
        try:
            part = pd.read_csv(Path(out_dir) / f"{key}_results.csv")
            if set(part["row_index"]) != test_rows or not part["row_index"].is_unique:
                raise common.PulseForgeError("row_index values do not match the shared test rows")
            actual = base.loc[part["row_index"], "actual_failure"].to_numpy()
            if not np.array_equal(actual, part["actual_failure"].to_numpy()):
                raise common.PulseForgeError("actual_failure does not match the dataset for these rows")
            if not np.array_equal(base.loc[part["row_index"], "UDI"].to_numpy(), part["UDI"].to_numpy()):
                raise common.PulseForgeError("UDI does not match the dataset for these rows")
            part = part.set_index("row_index")
            base.loc[part.index, score_col] = part[score_col].to_numpy()
            base.loc[part.index, pred_col] = part[pred_col].astype(int).to_numpy()
        except Exception as exc:
            statuses[key] = {**statuses[key], "status": "failed",
                             "error": f"alignment check failed: {type(exc).__name__}: {exc}"}
            base[score_col] = np.nan
            base[pred_col] = pd.array([pd.NA] * len(base), dtype="Int64")
    return base.reset_index(drop=True)


def comparison_table(statuses, out_dir) -> pd.DataFrame:
    import json
    rows = []
    for key in ORDER:
        if statuses[key]["status"] not in ("ok", "partial"):
            continue
        info = json.loads((Path(out_dir) / f"{key}_metrics.json").read_text(encoding="utf-8"))
        m = info["test_metrics"]
        rows.append({"model_key": key, "model": info["model"], "task": info["task"],
                     "threshold": info["threshold"]["value"],
                     **{k: m[k] for k in ("tn", "fp", "fn", "tp", "precision", "recall", "f1", "roc_auc",
                                          "pr_auc", "n_flagged", "n_rows", "n_actual_failures", "failure_rate")}})
    return pd.DataFrame(rows)


def apply_config(config: str) -> None:
    """config "stage5" (default): each module's current PARAMS and FEATURE_SET (Stage 5 selection).
    "tuned": the Stage 4 selection (STAGE4_PARAMS on the five raw sensors) - reproduces the Stage 4 results.
    "baseline": the Stage 2/3 BASELINE_PARAMS on the five raw sensors - reproduces the Stage 3 results."""
    for key in ORDER:
        mod = importlib.import_module(MODELS[key]["module"])
        if config == "baseline":
            mod.PARAMS = dict(mod.BASELINE_PARAMS); mod.FEATURE_SET = mod.STAGE4_FEATURE_SET
        elif config == "tuned":
            mod.PARAMS = dict(getattr(mod, "STAGE4_PARAMS", mod.PARAMS)); mod.FEATURE_SET = mod.STAGE4_FEATURE_SET


def run(selected, out_dir: Path, config: str = "stage5") -> int:
    if not common.DATASET_PATH.exists():
        print(f"ERROR: dataset not found at {common.DATASET_PATH}. Nothing was run.", file=sys.stderr)
        return 2
    try:
        split = common.make_split()
    except common.PulseForgeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_config(config)
    print(f"Configuration: {config} ({ {'stage5': 'Stage 5 settings: engineered features + Stage 5 parameters', 'tuned': 'Stage 4 settings: five raw sensors', 'baseline': 'Stage 2/3 baseline settings: five raw sensors'}[config] })")
    run_id = common.new_run_id()
    for name in LEGACY_OUTPUTS:
        if (out_dir / name).exists():
            print(f"NOTE: {name} in the output folder is a leftover from an older version and is not used. "
                  "You can delete it.")

    print(f"Run {run_id}: {len(split.X_train)} training rows, {len(split.X_test)} test rows "
          f"({int(split.y_test.sum())} test failures).")
    statuses = {k: {"status": "not_run", "seconds": 0.0} for k in ORDER}
    for key in ORDER:
        if key not in selected:
            continue
        print(f"\n=== {MODELS[key]['label']} ===", flush=True)
        statuses[key] = run_one(key, split, out_dir, run_id)
        s = statuses[key]
        print(f"-> {s['status'].upper()} ({s['seconds']}s)" + (f": {s['error']}" if "error" in s else ""))

    consolidated = consolidate(split, statuses, out_dir)
    consolidated.to_csv(out_dir / "consolidated_results.csv", index=False)
    comparison = comparison_table(statuses, out_dir)
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)

    all_ok = all(statuses[k]["status"] == "ok" for k in selected)
    common.write_json(out_dir / "run_summary.json", {
        "run_id": run_id,
        "config": config,
        "finished_utc": common.dt.datetime.now(common.dt.timezone.utc).isoformat(),
        "models_requested": [k for k in ORDER if k in selected],
        "all_requested_models_ok": all_ok,
        "all_four_models_ran": all(statuses[k]["status"] == "ok" for k in ORDER),
        "models": {k: {"label": MODELS[k]["label"], "task": MODELS[k]["task"], **statuses[k]} for k in ORDER},
        "split": {"test_size": common.TEST_SIZE, "random_state": common.RANDOM_STATE,
                  "n_train": int(len(split.X_train)), "n_test": int(len(split.X_test)),
                  "n_test_failures": int(split.y_test.sum())},
        "versions": common.package_versions(),
        "note": "Models are independent; predictions are never combined. Empty prediction cells mean "
                "'not available' (training row, or model not run/failed), never 'normal'.",
    })

    print("\n" + "=" * 72 + "\nSUMMARY (test set, thresholds chosen on training data only)")
    if len(comparison):
        show = comparison[["model", "precision", "recall", "f1", "roc_auc", "pr_auc"]].copy()
        print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for key in selected:
        s = statuses[key]
        if s["status"] != "ok":
            print(f"[{s['status'].upper()}] {MODELS[key]['label']}: {s.get('error', '')}")
    if all_ok:
        print(f"\nAll requested models ran. Files are in {out_dir}")
        print("Start the dashboard with: streamlit run dashboard/pump_dashboard.py")
        return 0
    print("\nNOT every requested model succeeded. See the messages above. Exit code 1.", file=sys.stderr)
    return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the four independent PulseForge models and collect their results.")
    parser.add_argument("--models", nargs="+", choices=[*ORDER, "all"], default=["all"],
                        help="which models to run (default: all four)")
    parser.add_argument("--check", action="store_true", help="only check data file and packages")
    parser.add_argument("--output-dir", type=Path, default=common.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--config", choices=["stage5", "tuned", "baseline"], default="stage5",
                        help="stage5 = Stage 5 settings (default); tuned = Stage 4 settings; baseline = Stage 2/3 settings (to reproduce Stage 3)")
    args = parser.parse_args(argv)
    selected = ORDER if "all" in args.models else [k for k in ORDER if k in args.models]
    if args.check:
        return 0 if check(selected) else 1
    return run(selected, args.output_dir, args.config)


if __name__ == "__main__":
    sys.exit(main())
