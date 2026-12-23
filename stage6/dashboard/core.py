"""Shared building blocks of the Stage 6 dashboard: theme, safe result loading, small UI components.
Nothing here knows about a specific dataset; AI4I and NASA Milling each have their own data module and views."""
from __future__ import annotations
from base64 import b64encode
from functools import lru_cache
import os
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(os.environ.get("PULSEFORGE_PROJECT_ROOT", Path(__file__).resolve().parents[2]))

# ----------------------------------------------------------------------------- palette (validated with the dataviz validator, dark mode, L 0.48-0.70, CVD/contrast checks pass)
BG, PANEL, BORDER, TEXT, MUTED = "#0E1217", "#151B23", "#263040", "#E6EAF0", "#93A0B4"
MODEL_COLOR = {"if": "#338ced", "eif": "#00a888", "rrcf": "#9887ef", "rf": "#e76624"}
MODEL_LABEL = {"if": "IF", "eif": "EIF", "rrcf": "RRCF", "rf": "RF"}
MODEL_FULL = {"if": "Isolation Forest", "eif": "Extended Isolation Forest", "rrcf": "Robust Random Cut Forest", "rf": "Random Forest"}
BASELINE_COLOR = {"run_order": "#C9A27E", "operating_conditions": "#7E8AA0", "prevalence": "#566073"}
ACCENT = {"ai4i": "#E0A526", "nasa": "#4FB3CF", "home": "#93A0B4"}
GOOD, WARN, BAD = "#0aac23", "#D28E05", "#eb6263"

pio.templates["pf"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, size=13),
    colorway=list(MODEL_COLOR.values()), margin=dict(l=10, r=10, t=84, b=10),
    xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER), yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.0, x=0), hoverlabel=dict(bgcolor=PANEL, bordercolor=BORDER, font_color=TEXT),
    title=dict(font=dict(size=15, color=TEXT), x=0, xanchor="left", y=0.97, yanchor="top")))
pio.templates.default = "pf"

CSS = f"""
<style>
.block-container {{padding-top: 6.5rem; padding-bottom: 3rem; max-width: 1280px;}}
[data-testid="stSidebar"] {{border-right: 1px solid {BORDER};}}
h1, h2, h3 {{letter-spacing: -0.01em;}}
.pf-head {{border-left: 4px solid var(--acc); padding: 2px 0 2px 14px; margin-bottom: 1.1rem;}}
.pf-head h1 {{margin: 0; font-size: 1.85rem; font-weight: 650;}}
.pf-head p {{margin: .25rem 0 0 0; color: {MUTED}; font-size: .98rem;}}
.pf-tag {{display:inline-block; font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; padding:2px 9px; border-radius:999px; border:1px solid var(--acc); color: var(--acc); margin-right:8px;}}
.pf-pill {{display:inline-block; font-size:.74rem; padding:2px 9px; border-radius:999px; border:1px solid {BORDER}; color:{MUTED}; background:{PANEL};}}
.pf-kpi {{background:{PANEL}; border:1px solid {BORDER}; border-radius:10px; padding:12px 16px; height:100%;}}
.pf-kpi .l {{font-size:.74rem; letter-spacing:.07em; text-transform:uppercase; color:{MUTED};}}
.pf-kpi .v {{font-size:1.75rem; font-weight:650; font-variant-numeric: tabular-nums; line-height:1.25;}}
.pf-kpi .s {{font-size:.8rem; color:{MUTED};}}
.pf-call {{border:1px solid {BORDER}; border-left:4px solid var(--c); background:{PANEL}; border-radius:8px; padding:10px 14px; margin:.5rem 0 1rem 0; font-size:.93rem;}}
.pf-call b.t {{color: var(--c);}}
.pf-card {{background:{PANEL}; border:1px solid {BORDER}; border-top:3px solid var(--acc); border-radius:10px; padding:18px 20px; height:100%;}}
.pf-card h3 {{margin:.1rem 0 .4rem 0;}}
.pf-card ul {{margin:.4rem 0 0 1.1rem; padding:0; color:{MUTED}; font-size:.92rem;}}
.pf-prov {{color:{MUTED}; font-size:.76rem; margin:-.2rem 0 1.1rem 0;}}
.pf-prov code {{font-size:.72rem; color:{MUTED}; background:transparent;}}
[data-testid="stDataFrame"] {{border:1px solid {BORDER}; border-radius:8px;}}
</style>
"""

def setup():
    st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------- result loading with friendly errors
class ResultError(Exception):
    pass

@st.cache_data(show_spinner=False)
def _read(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)

def read_csv(rel: str, required: tuple = ()) -> pd.DataFrame:
    p = Path(os.environ.get("PULSEFORGE_PROJECT_ROOT", ROOT)) / rel
    if not p.exists(): raise ResultError(f"missing file: {rel}")
    try: df = _read(str(p), p.stat().st_mtime)
    except Exception as e: raise ResultError(f"cannot read {rel}: {type(e).__name__}") from None
    if df.empty: raise ResultError(f"{rel} is empty")
    miss = [c for c in required if c not in df.columns]
    if miss: raise ResultError(f"{rel} does not have the expected columns: {', '.join(miss)}")
    return df.copy()

def need(registry: dict, *keys: str) -> dict:
    """Load the named result tables. If any is missing or malformed, show ONE clear panel (what, and how to regenerate) and stop this page only."""
    out, errs = {}, []
    for k in keys:
        rel, req, how = registry[k]
        try: out[k] = read_csv(rel, req)
        except ResultError as e: errs.append((str(e), how))
    if errs:
        st.error("**Some saved result files are missing or unreadable, so this page cannot be shown.**")
        for msg, how in errs: st.markdown(f"- `{msg}`  \n  regenerate with: `{how}`")
        st.caption("The dashboard only displays saved experimental results; it never recomputes models. Other pages are not affected.")
        st.stop()
    return out

def optional(registry: dict, key: str):
    rel, req, _ = registry[key]
    try: return read_csv(rel, req)
    except ResultError: return None

def parse_ci(s) -> tuple:
    """'0.373-0.508' -> (0.373, 0.508); anything else -> (nan, nan)."""
    import re
    m = re.match(r"^\s*(-?[\d.]+)\s*-\s*(-?[\d.]+)\s*$", str(s))
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)

# ----------------------------------------------------------------------------- UI components
def page_header(title: str, subtitle: str, dataset: str):
    acc = ACCENT[dataset]; tag = {"ai4i": "AI4I 2020 · synthetic", "nasa": "NASA Milling · real lab data", "home": "PulseForge"}[dataset]
    st.markdown(f'<div class="pf-head" style="--acc:{acc}"><span class="pf-tag" style="--acc:{acc}">{tag}</span>'
                f'<span class="pf-pill">saved experimental results · not live monitoring</span><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

@lru_cache(maxsize=3)
def _media(name, mime):
    """Bundle the small local hero assets in the Overview response."""
    data = (Path(__file__).parent / "static" / name).read_bytes()
    return f"data:{mime};base64," + b64encode(data).decode("ascii")


def hero():
    """Overview-only cinematic hero: silent looping video (illustrative machining footage) over a dark overlay, with a pause control.
    Fallbacks: poster image as the container background if playback fails; video hidden when the viewer prefers reduced motion."""
    HERO_VIDEO = _media("hero_loop.mp4", "video/mp4")
    HERO_VIDEO_WEBM = _media("hero_loop.webm", "video/webm")
    HERO_POSTER = _media("hero_poster.jpg", "image/jpeg")
    st.html(f"""
<style>
.pf-hero{{position:relative;overflow:hidden;border-radius:14px;border:1px solid {BORDER};min-height:340px;display:flex;align-items:flex-end;background:#0E1217;margin-bottom:1.1rem}}
.pf-hero::before,.pf-hero video{{position:absolute;right:0;top:0;width:61%;height:100%;object-fit:cover;object-position:40% 77%;mask-image:linear-gradient(90deg,transparent,#000 33%)}}
.pf-hero::before{{content:"";background:url('{HERO_POSTER}') 40% 77%/cover no-repeat}}
@media(max-width:900px){{.pf-hero::before,.pf-hero video{{width:100%;mask-image:none}}}}
.pf-hero.paused video{{display:none}}
.pf-hero::after{{content:"";position:absolute;inset:0;background:linear-gradient(90deg,rgba(14,18,23,.88) 0%,rgba(14,18,23,.55) 50%,rgba(14,18,23,.12) 100%),linear-gradient(0deg,rgba(14,18,23,.7) 0%,rgba(14,18,23,0) 40%)}}
.pf-hero .in{{position:relative;z-index:2;padding:2.2rem 2.2rem 1.6rem;max-width:760px}}
.pf-hero .k{{font:600 .72rem/1 sans-serif;letter-spacing:.18em;text-transform:uppercase;color:{ACCENT["ai4i"]}}}
.pf-hero h1{{margin:.6rem 0 .5rem;font:700 clamp(2.2rem,5vw,3.6rem)/1.02 sans-serif;color:{TEXT};letter-spacing:-.02em}}
.pf-hero p{{margin:0;color:#C3CCD9;font:400 1.02rem/1.5 sans-serif;max-width:min(48vw,570px)}}
.pf-hero .note{{margin-top:1rem;font:400 .76rem/1.4 sans-serif;color:{MUTED}}}
.pf-hero button{{position:absolute;z-index:3;top:12px;right:12px;background:rgba(14,18,23,.7);color:{TEXT};border:1px solid {BORDER};border-radius:999px;padding:.35rem .8rem;font:500 .78rem sans-serif;cursor:pointer}}
.pf-hero button:hover{{border-color:{ACCENT["ai4i"]}}}
@media (prefers-reduced-motion: reduce){{.pf-hero:not(.manual) video{{display:none}}}}
@media (max-width:640px){{.pf-hero{{min-height:380px}}.pf-hero p{{max-width:100%}}.pf-hero .in{{padding:1.4rem 1.2rem 1.2rem}}.pf-hero::after{{background:linear-gradient(0deg,rgba(14,18,23,.94) 0%,rgba(14,18,23,.6) 100%)}}}}
</style>
<div class="pf-hero" id="pf-hero">
  <video id="pf-vid" autoplay muted loop playsinline preload="metadata" poster="{HERO_POSTER}" aria-hidden="true" tabindex="-1"><source src="{HERO_VIDEO_WEBM}" type="video/webm"><source src="{HERO_VIDEO}" type="video/mp4"></video>
  <button id="pf-pause" type="button" aria-pressed="false" aria-label="Pause background motion">Pause motion</button>
  <div class="in"><div class="k">Predictive-maintenance research</div><h1>PulseForge</h1>
    <p>Anomaly detectors and a failure classifier for machine data, evaluated with strict train/test separation, on synthetic AI4I data and real NASA milling experiments.</p>
    <div class="note">Illustrative footage by Distill via Pexels. It is not connected to any machine or live data.</div></div>
</div>
""", unsafe_allow_javascript=True)
    st.html("""<script>
(function(){var h=document.getElementById('pf-hero'),v=document.getElementById('pf-vid'),b=document.getElementById('pf-pause');if(!h||!v||!b)return;
v.muted=true;function setP(p){h.classList.toggle('paused',p);b.textContent=p?'Play motion':'Pause motion';b.setAttribute('aria-pressed',p);b.setAttribute('aria-label',p?'Play background motion':'Pause background motion');try{if(p)v.pause();else v.play().catch(function(){setP(true)})}catch(e){}}
var mq=window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)');var stored=null;try{stored=sessionStorage.getItem('pf-paused')}catch(e){}
var start=(mq&&mq.matches)||stored==='1';setP(start);
b.onclick=function(){h.classList.add('manual');var p=!h.classList.contains('paused');try{sessionStorage.setItem('pf-paused',p?'1':'0')}catch(e){}setP(p)};
v.addEventListener('error',function(){setP(true)});var ss=v.querySelectorAll('source');ss[ss.length-1].addEventListener('error',function(){setP(true)});
})();</script>""", unsafe_allow_javascript=True)

def callout(kind: str, title: str, text: str):
    c = {"info": ACCENT["nasa"], "warn": WARN, "bad": BAD, "good": GOOD, "note": MUTED}[kind]
    st.markdown(f'<div class="pf-call" style="--c:{c}"><b class="t">{title}</b> &nbsp;{text}</div>', unsafe_allow_html=True)

def kpi(col, label: str, value: str, sub: str = ""):
    col.markdown(f'<div class="pf-kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)

def provenance(*files: str):
    st.markdown('<div class="pf-prov">Source: ' + " · ".join(f"<code>{f}</code>" for f in files) + "</div>", unsafe_allow_html=True)

def tier_badge(tier: str):
    if tier == "dev":
        callout("good", "Evidence tier: development cross-validation.", "Nested 5-fold cross-validation on the 7,000 development rows. This is the primary evidence; thresholds are chosen inside the training part of each fold.")
    else:
        callout("warn", "Evidence tier: historical locked-set aggregate.", "Stage 5 result on the 3,000 locked test rows, which were already read twice. Shown only as history; it is not used for selecting anything and cannot be re-run. Only aggregate numbers are shown, never individual rows.")

def style(fig: go.Figure, height: int = 360, legend: bool = True) -> go.Figure:
    t = fig.layout.title.text if fig.layout.title and fig.layout.title.text else ""
    if len(t) > 44 and "<br>" not in t:                       # long titles would be cut off on a phone: put the qualifier on a second, smaller line
        if " (" in t[10:]:
            i = t.index(" (", 10); t = f"{t[:i]}<br><sup>{t[i + 1:]}</sup>"
        else:
            mid = len(t) // 2; i = min((k for k, ch in enumerate(t) if ch == " "), key=lambda k: abs(k - mid), default=None)
            if i: t = f"{t[:i]}<br>{t[i + 1:]}"
        fig.update_layout(title_text=t)
    fig.update_layout(height=height, showlegend=legend)
    return fig

PLOT_CFG = {"displayModeBar": False}      # the zoom/pan toolbar covers chart titles on small screens and adds nothing for these static views

def fmt(x, d=3): return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"

PAGES: dict = {}      # filled by app.py with the navigation page objects so views can offer links (empty when a view runs alone, e.g. in tests)

def link(key: str, label: str):
    if key in PAGES: st.page_link(PAGES[key], label=label)
