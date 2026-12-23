"""PulseForge Stage 6 dashboard entry point. Start with:  python -m stage6.dashboard   (from the project folder)."""
from base64 import b64encode
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))     # project root, so `stage6` imports work however streamlit is started
import streamlit as st
from stage6.dashboard import core as C
from stage6.dashboard.views import monitor, home, about, ai4i_models, ai4i_failures, ai4i_explain, ai4i_robust, nasa_overview, nasa_results

LOGO = Path(__file__).with_name("pulseforge.png")
st.set_page_config(page_title="PulseForge", page_icon=str(LOGO), layout="wide", initial_sidebar_state="auto")
C.setup()
P = {"home": st.Page(home.render, title="Overview", icon="🏠", url_path="overview", default=True),
     "monitor": st.Page(monitor.render, title="Machine monitor", icon="📡", url_path="machine-monitor"),
     "ai4i_models": st.Page(ai4i_models.render, title="Model comparison", icon="📊", url_path="ai4i-models"),
     "ai4i_failures": st.Page(ai4i_failures.render, title="Failure types and tool wear", icon="🔧", url_path="ai4i-failures"),
     "ai4i_explain": st.Page(ai4i_explain.render, title="Explainability", icon="🔍", url_path="ai4i-explainability"),
     "ai4i_robust": st.Page(ai4i_robust.render, title="Robustness", icon="🛡️", url_path="ai4i-robustness"),
     "nasa_overview": st.Page(nasa_overview.render, title="Data and tool wear", icon="📈", url_path="nasa-data"),
     "nasa_results": st.Page(nasa_results.render, title="Tool-wear results", icon="🎯", url_path="nasa-results"),
     "about": st.Page(about.render, title="Method and limits", icon="📋", url_path="about")}
C.PAGES.update(P)
groups = {"PulseForge": [P["home"]], "Simulation lab": [P["monitor"]], "AI4I 2020 · synthetic": [P["ai4i_models"], P["ai4i_failures"], P["ai4i_explain"], P["ai4i_robust"]],
                     "NASA Milling · real lab data": [P["nasa_overview"], P["nasa_results"]], "About": [P["about"]]}
nav = st.navigation(groups, position="hidden")
# Keep the same brand icon when navigation changes the active page.
st.set_page_config(page_icon=str(LOGO))
with st.sidebar:
    st.html(
        f'<div style="display:flex;align-items:center;gap:10px;font-size:1.25rem;font-weight:700">'
        f'<img alt="" width="38" height="38" style="border-radius:8px" '
        f'src="data:image/png;base64,{b64encode(LOGO.read_bytes()).decode("ascii")}">'
        'PulseForge</div>'
    )
    for section, pages in groups.items():
        if section != "PulseForge":
            st.markdown(f"**{section}**")
        for page in pages:
            st.page_link(page, label=page.title, icon=page.icon)
st.sidebar.caption("Offline research + simulator · No hardware connected")
nav.run()
