"""Model 2: Extended Isolation Forest (EIF) - independent anomaly detector.

Stage 1 called PyOD's `IForest` "EIF". That is only a wrapper around scikit-learn's standard
Isolation Forest (checked in the installed pyod source), so it was NOT extended.

This version uses the `isotree` library with `ndim=5`: every split is a random hyperplane across
ALL five sensors (random normal coefficients), instead of a cut along one sensor. That is the idea
of Extended Isolation Forest (Hariri et al., 2019), here at its fully extended level.

Honest note: the reference `eif` package does not build on current toolchains, so isotree's
implementation is used. It follows the same idea but is not byte-for-byte the reference code
(for example it picks the cut point inside the projected range of the data in the node).

Trained on normal training rows only. No labels, no other model.
Run alone:  python -m src.anomaly_model_eif
"""
from __future__ import annotations

from pathlib import Path

from src.common import (with_feature_set, DEFAULT_OUTPUT_DIR, FEATURES, RANDOM_STATE, make_split, new_run_id,
                        run_anomaly_model, scale_on_normal)

KEY = "eif"
BASELINE_PARAMS = {  # Stage 2/3 settings, kept unchanged so the Stage 3 baseline can be re-run
    "ntrees": 200,
    "sample_size": 256,
    "ndim": len(FEATURES),   # >1 means hyperplane (extended) splits; 1 would be the standard IF
    "ntry": 1,
    "coefs": "normal",       # Gaussian coefficients, as in the EIF paper
    "prob_pick_avg_gain": 0,   # no gain-based split picking: purely random hyperplanes
    "prob_pick_pooled_gain": 0,
    "random_seed": RANDOM_STATE,
}


# Stage 4 selection (development-fold search, confirmed on the locked rows; see stage4/ and the Stage 4 report).
# ndim=3: each split is a random hyperplane over 3 of the 5 sensors; prob_pick_avg_gain=1.0 chooses each cut point
# by an (unsupervised) variance-gain criterion instead of purely at random. No labels are involved.
# Stage 5: model inputs. Stage 4 and earlier used "F0_original" (the five raw sensors). The Stage 5 choice was made on DEV folds only
# (see stage5/results and the Stage 5 report); run_pipeline.py --config tuned|baseline switches back to the raw sensors.
FEATURE_SET = "F7_core3_noabs"
STAGE4_FEATURE_SET = "F0_original"
STAGE4_PARAMS = {
    "ntrees": 500, "sample_size": 2048, "ndim": 3, "ntry": 1, "coefs": "uniform",
    "prob_pick_avg_gain": 1.0, "prob_pick_pooled_gain": 0, "scoring_metric": "depth", "random_seed": RANDOM_STATE,
}

# Stage 5 selection (development folds only). ndim=2 hyperplanes over 2 of the 6 inputs, 4,096-row samples, cut points picked by an
# unsupervised variance-gain criterion half of the time. Chosen as the best of 8 random DEV configurations plus the Stage 4 setting.
PARAMS = {
    "ntrees": 300, "sample_size": 4096, "ndim": 2, "ntry": 1, "coefs": "uniform",
    "prob_pick_avg_gain": 0.5, "prob_pick_pooled_gain": 0, "scoring_metric": "depth", "random_seed": RANDOM_STATE,
}


def score_fn(normal, query, params=None):
    import isotree  # imported here so a missing package gives a clear error for this model only

    params = PARAMS if params is None else params
    params = dict(params); scaler = params.pop("scaler", "standard")   # optional Stage 5 key; default = Stage 2-4 behaviour
    normal_s, query_s = scale_on_normal(normal, query, kind=scaler)
    model = isotree.IsolationForest(**params, nthreads=1).fit(normal_s)
    return model.predict(query_s)  # isotree: higher = more anomalous (average-depth based)


def run(split=None, output_dir: Path | None = None, run_id: str | None = None) -> dict:
    import isotree  # noqa: F401  (fail early and clearly if missing)

    return run_anomaly_model(
        key=KEY, display_name="Extended Isolation Forest (EIF)", algorithm="Extended Isolation Forest",
        library="isotree IsolationForest (ndim and split rule: see params)", params=PARAMS, score_fn=score_fn,
        split=with_feature_set(split or make_split(), FEATURE_SET), output_dir=output_dir or DEFAULT_OUTPUT_DIR,
        run_id=run_id or new_run_id(),
        notes=["Hyperplane splits (ndim>1, see params). Not PyOD IForest, which is standard IF.",
               "isotree implementation, not the reference `eif` package (it does not build on current Cython)."],
    )


if __name__ == "__main__":
    import json
    print(json.dumps(run()["metrics"]["test_metrics"], indent=2))
