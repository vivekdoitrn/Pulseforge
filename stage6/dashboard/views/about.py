"""About: protocol, integrity, what is not claimed, and where every number comes from."""
import json
import pandas as pd, streamlit as st
from stage6.dashboard import core as C, ai4i_data as A, nasa_data as N

def _prov(reg):
    rows = []
    for k, (rel, req, how) in reg.items():
        p = C.ROOT / rel; ok = p.exists()
        try: n = len(C.read_csv(rel)) if ok else None
        except C.ResultError: n, ok = None, False
        rows.append({"File": rel, "Status": "✔ found" if ok else "✘ missing/unreadable", "Rows": n})
    return pd.DataFrame(rows)

def render():
    C.page_header("About, method and limits", "How the experiments were run, what is and is not claimed, and where every number comes from.", "home")
    st.subheader("Method in brief")
    st.markdown("**AI4I 2020.** 10,000 rows split into 7,000 development rows and 3,000 locked rows. Everything new in Stage 6 uses only the development rows (nested 5-fold cross-validation, thresholds chosen inside the training part). The locked rows were read twice in earlier stages and are not read again; only Stage 5 aggregate results appear here, labelled as history.\n\n"
                "**NASA Milling.** 167 runs, 16 cases, one run excluded for a documented structural deviation. The wear label (VB ≥ 0.3 mm, with 0.2 and 0.4 mm checks) is a project-chosen definition. Leave-one-case-out testing, healthy-only fitting for the unsupervised models, thresholds from inner folds, case-level bootstrap intervals.\n\n"
                "**Models.** Isolation Forest, Extended Isolation Forest and Robust Random Cut Forest are *semi-supervised* detectors (fitted on normal rows; labels pick the normal rows and thresholds). Random Forest is fully supervised. They are independent: no ensemble is used, because combining them did not help.")
    st.subheader("What is not claimed")
    st.markdown("- No real-time machine connection. The separate simulator uses generated inputs and demo models only.\n- No remaining-useful-life prediction and no time-series forecasting.\n- No industrial or real-world validation: AI4I is synthetic and NASA Milling has 16 tools.\n- No comparison between the two datasets.\n- SHAP and sensitivity describe the models, not physical causes.")
    st.subheader("Project integrity")
    f = C.ROOT / "stage6/results/phase3/nasa/verify_phase3_final.json"
    if f.exists():
        try:
            v = json.loads(f.read_text()); st.markdown(f"Historical manifest *before_phase3*: **{v.get('protected_files', '?')}** protected files (original project, Phase 1, Phase 2), changed outside `.git`: **{len(v.get('changed_non_git', []))}**, missing: **{len(v.get('missing_non_git', []))}**.")
        except Exception: st.caption("Integrity record unreadable.")
    else: st.caption("No integrity record found.")
    st.subheader("Where every number comes from")
    t1, t2 = st.tabs(["AI4I result files", "NASA result files"])
    t1.dataframe(_prov(A.REG), hide_index=True, width="stretch"); t2.dataframe(_prov(N.REG), hide_index=True, width="stretch")
    st.caption("The dashboard reads these saved files only. It does not recompute models, read raw datasets, or run the original pipeline.")
