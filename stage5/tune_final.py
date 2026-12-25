"""Stage 5: modest re-tune of RF/IF/EIF on the chosen feature sets (DEV folds only; locked rows never touched).
The Stage 4 hyper-parameters were tuned on the 5 raw sensors, so we check a small random neighbourhood. Seeded, logged, every config kept.
Usage: python -m stage5.tune_final rf|if|eif|rrcf"""
import random, sys
from stage5.screen import evaluate, stage4_params
F15 = set(range(15))
def rf():
    rng = random.Random(5); base = stage4_params("rf")
    evaluate("rf", base, "F8_derived_only", F15, "retune: Stage 4 params")
    for _ in range(14):
        p = dict(base, n_estimators=300, max_depth=rng.choice([6, 8, 10, 12, 16, None]), min_samples_leaf=rng.choice([1, 2, 3, 5, 8]),
                 min_samples_split=rng.choice([2, 5, 10]), max_features=rng.choice([2, 3, 4, 5]), class_weight=rng.choice([None, "balanced_subsample"]))
        evaluate("rf", p, "F8_derived_only", F15, "retune: random search")
def iforest():
    rng = random.Random(6); base = stage4_params("if")
    for _ in range(8):
        p = dict(base, max_samples=rng.choice([256, 1024, 3000, 6000]), max_features=rng.choice([0.4, 0.6, 0.8, 1.0]), n_estimators=rng.choice([200, 400]))
        for sc in ("standard", "quantile"): evaluate("if", dict(p, scaler=sc), "F8_derived_only", F15, "retune: random search")
def eif():
    rng = random.Random(7); base = stage4_params("eif")
    for _ in range(8):
        p = dict(base, ndim=rng.choice([2, 3, 4, 6]), sample_size=rng.choice([256, 1024, 2048, 4096]), prob_pick_avg_gain=rng.choice([0.0, 0.5, 1.0]), ntrees=300)
        evaluate("eif", p, "F7_core3_noabs", F15, "retune: random search")
def rrcf():
    from stage5.screen import RRCF_SCREEN
    full = stage4_params("rrcf"); full.pop("score", None)
    for fs in ("F8_derived_only", "F0_original"):
        evaluate("rrcf", full, fs, set(range(5)), "Stage 4 full RRCF config, 5 folds")
if __name__ == "__main__":
    {"rf": rf, "if": iforest, "eif": eif, "rrcf": rrcf}[sys.argv[1]]()
