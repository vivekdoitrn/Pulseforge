"""Model 3: Robust Random Cut Forest (RRCF) - independent anomaly detector.

What was wrong in Stage 1 (verified with the installed rrcf 0.4.4): trees store points under the
integer label given at insertion, so `tuple(row) in tree.leaves` was always False, every score fell
back to 0, and every test row was flagged.

The correct way to score a NEW point with rrcf, used here:
    tree.insert_point(point, index="probe")   # put it into the tree
    score = tree.codisp("probe")              # collusive displacement: how much it disturbs the tree
    tree.forget_point("probe")                # take it out again (tree is restored exactly)
The score of a row is the mean CoDisp over all trees. Higher = more anomalous.

Each tree is built from 128 random NORMAL training rows (seeded), so results are reproducible.
Trees are processed in parallel, one tree per worker, rows always in the same order.
No labels, no other model.   Run alone:  python -m src.anomaly_model_rrcf
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common import (with_feature_set, DEFAULT_OUTPUT_DIR, RANDOM_STATE, make_split, new_run_id,
                        run_anomaly_model, scale_on_normal)

KEY = "rrcf"
# Stage 2/3 settings. Kept unchanged so the Stage 3 baseline can always be re-run (`BASELINE_PARAMS`).
NUM_TREES = 50
TREE_SIZE = 128
BASELINE_PARAMS = {"num_trees": NUM_TREES, "tree_size": TREE_SIZE, "random_state": RANDOM_STATE,
                   "score": "mean CoDisp over all trees"}
# Stage 4 selection (development-fold search, confirmed on the locked rows; see stage4/ and the Stage 4 report):
# displacement ("disp") instead of collusive displacement, bigger trees, more trees, and the mean of log(1 + score).
# Stage 5: model inputs. Stage 4 and earlier used "F0_original" (the five raw sensors). The Stage 5 choice was made on DEV folds only
# (see stage5/results and the Stage 5 report); run_pipeline.py --config tuned|baseline switches back to the raw sensors.
FEATURE_SET = "F8_derived_only"
STAGE4_FEATURE_SET = "F0_original"
PARAMS = {"num_trees": 200, "tree_size": 1024, "random_state": RANDOM_STATE, "measure": "disp",
          "aggregation": "mean_log", "scaler": "standard",
          "score": "mean over trees of log(1 + displacement)"}
_PROBE = "probe"  # label for the temporary point (sample points use integer labels)


STAGE4_PARAMS = dict(PARAMS)   # the Stage 4 selection, kept so `--config tuned` reproduces Stage 4 exactly

def _scores_from_one_tree(seed: int, normal: np.ndarray, query: np.ndarray, tree_size: int,
                          measure: str = "codisp") -> np.ndarray:
    import rrcf

    rng = np.random.default_rng(seed)
    sample = rng.choice(len(normal), size=min(tree_size, len(normal)), replace=False)
    tree = rrcf.RCTree(random_state=seed)
    for leaf_label, row in enumerate(sample):
        tree.insert_point(normal[row], index=leaf_label)
    out = np.empty(len(query))
    for k, point in enumerate(query):
        tree.insert_point(point, index=_PROBE)
        out[k] = tree.codisp(_PROBE) if measure == "codisp" else tree.disp(_PROBE)
        tree.forget_point(_PROBE)
    return out


def score_matrix(normal, query, num_trees: int, tree_size: int, scaler: str = "standard",
                 measure: str = "codisp", n_jobs: int = -1, seed: int = RANDOM_STATE) -> np.ndarray:
    """Score of every query row in every tree, shape (num_trees, n_query).

    Tree t always uses seed `seed` + t (default RANDOM_STATE + t), so the first k trees of a bigger forest are exactly
    the k-tree forest. The final score of a row is an aggregate (default: the mean) over axis 0.
    """
    from joblib import Parallel, delayed

    normal_s, query_s = scale_on_normal(normal, query, kind=scaler)
    per_tree = Parallel(n_jobs=n_jobs)(
        delayed(_scores_from_one_tree)(seed + t, normal_s, query_s, tree_size, measure)
        for t in range(num_trees)
    )
    return np.asarray(per_tree)


def score_fn(normal, query, params=None):
    params = PARAMS if params is None else params
    per_tree = score_matrix(normal, query, params["num_trees"], params["tree_size"],
                            scaler=params.get("scaler", "standard"), measure=params.get("measure", "codisp"),
                            seed=params.get("random_state", RANDOM_STATE))
    if params.get("aggregation", "mean") == "mean_log":
        return np.log1p(per_tree).mean(axis=0)   # average of log(1 + score): less dominated by a few extreme trees
    return per_tree.mean(axis=0)


def run(split=None, output_dir: Path | None = None, run_id: str | None = None) -> dict:
    import rrcf  # noqa: F401  (fail early and clearly if missing)

    return run_anomaly_model(
        key=KEY, display_name="Robust Random Cut Forest (RRCF)", algorithm="Robust Random Cut Forest",
        library="rrcf RCTree", params=PARAMS, score_fn=score_fn,
        split=with_feature_set(split or make_split(), FEATURE_SET), output_dir=output_dir or DEFAULT_OUTPUT_DIR,
        run_id=run_id or new_run_id(),
        notes=["Test rows are scored by insert_point -> codisp -> forget_point (Stage 1 never inserted them)."],
    )


if __name__ == "__main__":
    import json
    print(json.dumps(run()["metrics"]["test_metrics"], indent=2))
