"""Optional offline build only. Run with python -m stage6.build_demo_forests."""
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from stage6.dashboard import simulation as sim


def length(n):
    if n <= 2:
        return float(n == 2)
    return 2 * (np.log(n - 1) + np.euler_gamma - (n - 1) / n)


def export(tree, norm=None):
    def walk(i, depth):
        left, right = int(tree.children_left[i]), int(tree.children_right[i])
        if left < 0:
            value = tree.value[i, 0]
            leaf = (depth + length(tree.n_node_samples[i])) / norm if norm else value[1] / value.sum()
            nodes[i] = [float(leaf)]
        else:
            nodes[i] = [int(tree.feature[i]), float(tree.threshold[i]), left, right]
            walk(left, depth + 1)
            walk(right, depth + 1)
    nodes = [None] * tree.node_count
    walk(0, 0)
    return nodes


def build():
    data = pd.read_csv(Path(__file__).parent / "results/phase2/xai_rf_shap_oof.csv")
    assert len(data) == data.row_index.nunique() == 7000
    x = data[["val_" + f for f in ("RotSpeed", "ToolWear", "TempDiff", "Power", "Strain")]].to_numpy()
    y = data.y.to_numpy()
    assert np.isfinite(x).all() and set(y) == {0, 1}
    rf = RandomForestClassifier(n_estimators=64, max_depth=10, random_state=42).fit(x, y)
    normal = x[y == 0]
    iso = IsolationForest(n_estimators=64, max_samples=256, random_state=42).fit(normal)
    payload = dict(rf=[export(t.tree_) for t in rf.estimators_],
                   cut=float(np.quantile(-iso.score_samples(normal), .98)))
    payload["if"] = [export(t.tree_, length(256)) for t in iso.estimators_]
    sim.MODEL.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
    sim.models.cache_clear()
    np.testing.assert_allclose([sim.score(row) for row in x],
                               np.column_stack([rf.predict_proba(x)[:, 1], -iso.score_samples(x)]),
                               rtol=0, atol=1e-12)


if __name__ == "__main__":
    build()
