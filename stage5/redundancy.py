"""Stage 5: redundancy / misleading-feature check on DEV rows (labels not used except for the per-failure-type mean comparison)."""
import json, numpy as np, pandas as pd
from stage5 import engine5 as E
from src import features as F

def main():
    d = E.dev(); X = F.add_engineered(d[F.ORIGINAL])[F.ORIGINAL + F.ENGINEERED]; fl = E.type_flags(); y = E.y_dev()
    corr = X.corr(); corr.to_csv(E.RESULTS / "feature_corr.csv")
    def vif(cols):
        Z = X[cols].to_numpy(float); Z = (Z - Z.mean(0)) / Z.std(0); out = {}
        for j, c in enumerate(cols):
            o = np.delete(Z, j, 1); b = np.linalg.lstsq(np.c_[o, np.ones(len(o))], Z[:, j], rcond=None)[0]; r = Z[:, j] - np.c_[o, np.ones(len(o))] @ b
            out[c] = float(1 / max(1e-12, r.var() / Z[:, j].var()))
        return out
    sets = {n: vif(c) for n, c in F.FEATURE_SETS.items() if n in ("F0_original", "F5_core3", "F7_core3_noabs", "F8_derived_only")}
    sets["all_ten"] = vif(F.ORIGINAL + F.ENGINEERED)
    # row-position proxy: how well does each feature track file position (Spearman with row_index)?
    pos = d["row_index"].rank()
    proxy = {c: float(X[c].rank().corr(pos)) for c in X.columns}
    # per failure type: standardised mean difference (failure of that type vs all non-failures), to show which feature carries which signal
    z = (X - X[y == 0].mean()) / X[y == 0].std(); eff = {t: {c: float(z.loc[fl[t] == 1, c].mean()) for c in X.columns} for t in E.TYPES if (fl[t] == 1).sum()}
    json.dump({"vif": sets, "rowpos_spearman": proxy, "type_effect_size_sd": eff}, open(E.RESULTS / "redundancy.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(sets).round(1).to_string()); print(pd.Series(proxy).round(3).to_dict()); print(pd.DataFrame(eff).round(2).to_string())
main()
