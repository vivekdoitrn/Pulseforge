"""Stage 5: small controlled grids for the two research detectors (LOF, One-Class SVM) and the scaling/transform comparison for
IF/EIF (RRCF scaling is compared separately). DEV folds only. Usage: python -m stage5.tune_extra lof|ocsvm|scaling"""
import itertools, sys
from stage5.screen import evaluate, stage4_params
F15 = set(range(15)); SETS = ["F0_original", "F5_core3", "F7_core3_noabs", "F8_derived_only"]
SCALERS = ["standard", "robust", "quantile", "yeojohnson"]

def lof():
    for fs, k, sc, met in itertools.product(SETS, [10, 20, 35, 50, 100, 200, 400], SCALERS, ["euclidean", "manhattan"]):
        evaluate("lof", {"n_neighbors": k, "scaler": sc, "metric": met}, fs, F15, "grid: lof")

def ocsvm():
    for fs, nu, g, sc in itertools.product(SETS, [0.005, 0.01, 0.05, 0.1, 0.2], ["scale", 0.01, 0.03, 0.1, 0.3], SCALERS):
        evaluate("ocsvm", {"nu": nu, "gamma": g, "kernel": "rbf", "scaler": sc}, fs, F15, "grid: ocsvm")

def scaling():
    for model, fs in (("if", "F8_derived_only"), ("if", "F0_original"), ("eif", "F7_core3_noabs"), ("eif", "F0_original")):
        for sc in ["none"] + SCALERS:
            p = dict(stage4_params(model)); p["scaler"] = sc
            evaluate(model, p, fs, F15, f"scaling comparison ({sc})")

if __name__ == "__main__":
    {"lof": lof, "ocsvm": ocsvm, "scaling": scaling}[sys.argv[1]]()
