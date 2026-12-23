"""Home: what PulseForge is, what the evidence tiers mean, and the two completely separate sections."""
import streamlit as st
from stage6.dashboard import core as C

def render():
    C.hero()
    C.link("monitor", "▶  Try the machine simulator →")
    st.caption("The simulator generates readings. The AI4I and NASA research pages show saved experimental results. No machine is connected.")
    a, b = st.columns(2, gap="large")
    a.markdown(f'<div class="pf-card" style="--acc:{C.ACCENT["ai4i"]}"><span class="pf-tag" style="--acc:{C.ACCENT["ai4i"]}">AI4I 2020</span><h3>Synthetic machine data</h3>'
               '<p style="color:#93A0B4;margin:0">10,000 simulated products, each with five sensor readings. Failure classification and anomaly detection.</p>'
               "<ul><li>Model comparison and precision-recall trade-offs</li><li>Failure types and the tool-wear (TWF) limit</li><li>Explainability: SHAP and sensitivity</li><li>Robustness to sensor faults and shift</li></ul></div>", unsafe_allow_html=True)
    b.markdown(f'<div class="pf-card" style="--acc:{C.ACCENT["nasa"]}"><span class="pf-tag" style="--acc:{C.ACCENT["nasa"]}">NASA Milling</span><h3>Real lab milling experiments</h3>'
               '<p style="color:#93A0B4;margin:0">Vibration, acoustic-emission and motor-current signals from 16 cutting-tool cases, with measured flank wear.</p>'
               "<ul><li>Dataset validation and wear curves</li><li>Worn-tool detection on unseen cases</li><li>Sensitivity to the wear threshold</li><li>Honest comparison with trivial baselines</li></ul></div>", unsafe_allow_html=True)
    a.write(""); b.write("")
    with a: C.link("ai4i_models", "Open the AI4I section →")
    with b: C.link("nasa_overview", "Open the NASA section →")
    st.subheader("How to read the evidence")
    c = st.columns(3)
    c[0].markdown("**Development cross-validation**  \nThe main evidence. Models are trained and tested on different parts of the 7,000 development rows; thresholds are chosen without looking at the part being tested.")
    c[1].markdown("**Historical locked-set aggregate**  \nStage 5 numbers on 3,000 rows that were read twice. Shown only as history, labelled as such, and never used for choosing anything.")
    c[2].markdown("**Leave-one-case-out (NASA)**  \nEach cutting tool in turn is held out completely; the model never sees any run of it. Intervals are computed over cases.")
    st.subheader("Two rules that keep the numbers honest")
    st.markdown("- **The two datasets are never compared or combined.** Each section has its own data, features, model settings and metrics; the colour bar at the top of each page tells you where you are.\n"
                "- **Every metric is shown next to its chance level.** A PR-AUC only means something against the share of positive rows, so that line is always drawn.")
