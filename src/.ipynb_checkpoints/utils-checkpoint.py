"""
src/utils.py
────────────────────────────────────────────────────────────────────────────────
Shared utilities for the HR Analytics Dashboard
Career Progression & Promotion Gap Analysis — Palo Alto Networks
Author : Rishi Prajapati  |  Program : Unified Mentor Internship  |  2026
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")

# ── Brand / Color System ───────────────────────────────────────────────────────
PAN_NAVY   = "#0f2244"
PAN_ORANGE = "#FA4616"

COLORS = {
    "primary":  PAN_NAVY,
    "accent":   PAN_ORANGE,
    "success":  "#00A878",
    "warning":  "#F4A261",
    "danger":   "#E63946",
    "info":     "#457B9D",
    "purple":   "#7C3AED",
    "teal":     "#0097A7",
    "bg":       "#F4F6FB",
    "card":     "#FFFFFF",
    "text":     "#1A202C",
    "muted":    "#6B7280",
    "border":   "#E2E8F0",
}

CLUSTER_COLORS = {
    "Fast-Track Performers":          "#457B9D",
    "Stable Long-Term Contributors":  "#00A878",
    "Promotion-Stalled Employees":    "#FA4616",
    "Early-Career Explorers":         "#F4A261",
    "High-Risk Stagnation Profiles":  "#7C3AED",
}

GAP_PALETTE    = {"High": "#E63946", "Medium": "#F4A261", "Low": "#00A878"}
GAP_SCALE      = ["#00A878", "#F4A261", "#E63946"]   # low → high

PLOTLY_TEMPLATE = "plotly_white"

# ── Data Loading ───────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading workforce data…")
def load_data() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "hr_final_scored.csv")
    if not os.path.exists(path):
        st.error("❌ Processed data not found. Run `python run_pipeline.py` first.")
        st.stop()
    df = pd.read_csv(path)
    # Guarantee derived columns exist
    if "Attrition_num" not in df.columns:
        df["Attrition_num"] = df["Attrition"].map({"Yes": 1, "No": 0})
    if "cluster_label" not in df.columns:
        _names = {
            0: "Fast-Track Performers",
            1: "Stable Long-Term Contributors",
            2: "Promotion-Stalled Employees",
            3: "Early-Career Explorers",
            4: "High-Risk Stagnation Profiles",
        }
        df["cluster_label"] = df.get("cluster", 0).map(_names)
    return df


# ── CSS Injection ──────────────────────────────────────────────────────────────
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #091628 0%, #0f2244 40%, #162d55 100%) !important;
    border-right: 1px solid rgba(250,70,22,0.25);
}
[data-testid="stSidebar"] * { color: #d1dde9 !important; }
[data-testid="stSidebar"] .stSelectbox label { color: #8fa8c0 !important; font-size:0.78rem !important; text-transform:uppercase; letter-spacing:0.06em; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.08) !important; }
[data-testid="stSidebarNav"] { background: transparent !important; }
[data-testid="stSidebarNav"] a { color: #8fa8c0 !important; font-size:0.85rem !important; border-radius:8px !important; }
[data-testid="stSidebarNav"] a:hover,
[data-testid="stSidebarNav"] a[aria-current="page"] { background: rgba(250,70,22,0.15) !important; color: #FA4616 !important; }

/* ── Main area ── */
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1440px;
}

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 1px 6px rgba(15,34,68,0.07);
    transition: transform .18s ease, box-shadow .18s ease;
    border-top: 3px solid #FA4616;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(15,34,68,0.13);
}
[data-testid="stMetricValue"]  { font-size:2rem !important; font-weight:800 !important; color:#0f2244 !important; }
[data-testid="stMetricLabel"]  { font-size:0.72rem !important; font-weight:600 !important; color:#6B7280 !important; text-transform:uppercase; letter-spacing:0.07em; }
[data-testid="stMetricDelta"]  { font-size:0.82rem !important; font-weight:600 !important; }

/* ── Section header ── */
.section-hdr {
    display: flex;
    align-items: center;
    gap: 10px;
    background: linear-gradient(90deg, #0f2244, #1a3360);
    color: white;
    padding: 11px 20px;
    border-radius: 10px;
    font-size: 0.9rem;
    font-weight: 600;
    margin-bottom: 14px;
    border-left: 4px solid #FA4616;
    letter-spacing: 0.025em;
}

/* ── Page hero ── */
.page-hero {
    background: linear-gradient(135deg, #0f2244 0%, #1e4080 60%, #243d6e 100%);
    border-radius: 16px;
    padding: 30px 36px;
    margin-bottom: 28px;
    border-bottom: 4px solid #FA4616;
    box-shadow: 0 10px 40px rgba(15,34,68,0.22);
    position: relative;
    overflow: hidden;
}
.page-hero::after {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(250,70,22,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.page-hero h1 { color: white !important; margin: 0 0 8px 0; font-size: 1.75rem; font-weight: 800; }
.page-hero p  { color: #8fa8c0 !important; margin: 0; font-size: 0.93rem; line-height: 1.6; }
.page-hero .badge-row { margin-top: 14px; display:flex; gap:8px; flex-wrap:wrap; }
.hero-badge {
    background: rgba(250,70,22,0.18);
    color: #FA4616 !important;
    border: 1px solid rgba(250,70,22,0.35);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
}

/* ── Insight card ── */
.insight-card {
    background: white;
    border-radius: 12px;
    padding: 18px 20px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(15,34,68,0.06);
    margin-bottom: 14px;
}
.insight-card .ic-title { font-size:0.88rem; font-weight:700; color:#0f2244; margin-bottom:6px; }
.insight-card .ic-body  { font-size:0.84rem; color:#4A5568; line-height:1.65; margin:0; }

/* ── Alert banners ── */

.alert-critical { background:#FFF5F5; border:1px solid #FEB2B2; border-left:5px solid #E63946; padding:14px 18px; border-radius:10px; margin-bottom:10px; color:#1A202C !important; }
.alert-warning  { background:#FFFBEB; border:1px solid #FCD34D; border-left:5px solid #F4A261; padding:14px 18px; border-radius:10px; margin-bottom:10px; color:#1A202C !important; }
.alert-success  { background:#F0FFF4; border:1px solid #9AE6B4; border-left:5px solid #00A878; padding:14px 18px; border-radius:10px; margin-bottom:10px; color:#1A202C !important; }

/* ── Cluster badge ── */
.cl-badge { display:inline-block; padding:3px 11px; border-radius:20px; font-size:0.75rem; font-weight:600; color:white; }

/* Misc ── */
#MainMenu, footer, .css-1lsmgbg { visibility: hidden; }
.divider { height:2px; background:linear-gradient(90deg,#FA4616,transparent); border-radius:2px; margin:20px 0; }
</style>
"""


def apply_styles():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar(df: pd.DataFrame) -> pd.DataFrame:
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding:16px 0 4px 0;">
            <div style="background:#FA4616; color:white; padding:10px 18px; border-radius:10px;
                        font-weight:800; font-size:1.05rem; letter-spacing:0.04em; box-shadow:0 4px 16px rgba(250,70,22,0.35);">
                🔒 PAN HR Analytics
            </div>
            <div style="color:#5a7a9a; font-size:0.72rem; margin-top:8px; font-weight:500; letter-spacing:0.04em;">
                CAREER PROGRESSION INTELLIGENCE
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")
        st.markdown('<p style="color:#8fa8c0;font-size:0.72rem;font-weight:700;letter-spacing:0.1em;margin:0 0 10px 0;">🔍 GLOBAL FILTERS</p>', unsafe_allow_html=True)

        dept_opts    = ["All Departments"] + sorted(df["Department"].unique().tolist())
        cluster_opts = ["All Clusters"]    + sorted(df["cluster_label"].dropna().unique().tolist())
        gap_opts     = ["All Risk Levels", "High", "Medium", "Low"]
        level_opts   = ["All Levels"]      + [str(l) for l in sorted(df["JobLevel"].unique().tolist())]

        sel_dept    = st.selectbox("Department",       dept_opts)
        sel_cluster = st.selectbox("Career Cluster",   cluster_opts)
        sel_gap     = st.selectbox("Promotion Risk",   gap_opts)
        sel_level   = st.selectbox("Job Level",        level_opts)

        fdf = df.copy()
        if sel_dept    not in ("All Departments", "All"): fdf = fdf[fdf["Department"]          == sel_dept]
        if sel_cluster not in ("All Clusters",    "All"): fdf = fdf[fdf["cluster_label"]        == sel_cluster]
        if sel_gap     not in ("All Risk Levels", "All"): fdf = fdf[fdf["promotion_gap_score"]   == sel_gap]
        if sel_level   not in ("All Levels",      "All"): fdf = fdf[fdf["JobLevel"].astype(str)  == sel_level]

        st.markdown("---")
        pct = len(fdf) / len(df) * 100
        st.markdown(f"""
        <div style="background:rgba(250,70,22,0.1);border:1px solid rgba(250,70,22,0.25);border-radius:10px;padding:14px;text-align:center;">
            <div style="font-size:1.6rem;font-weight:800;color:#FA4616;">{len(fdf):,}</div>
            <div style="font-size:0.72rem;color:#8fa8c0;margin-top:2px;">of {len(df):,} employees ({pct:.0f}%)</div>
            <div style="background:rgba(255,255,255,0.1);border-radius:6px;height:6px;margin-top:10px;overflow:hidden;">
                <div style="background:#FA4616;height:6px;width:{pct:.0f}%;border-radius:6px;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("""
        <div style="color:#5a7a9a;font-size:0.72rem;text-align:center;line-height:1.9;">
            <b style="color:#8fa8c0;">Dataset</b> · IBM HR Attrition (1,470 records)<br>
            <b style="color:#8fa8c0;">Author</b> · Rishi Prajapati<br>
            <b style="color:#8fa8c0;">Org</b> · Palo Alto Networks<br>
            <b style="color:#8fa8c0;">Program</b> · Unified Mentor · 2026
        </div>
        """, unsafe_allow_html=True)

    return fdf


# ── Layout helpers ─────────────────────────────────────────────────────────────
def section(title: str):
    st.markdown(f'<div class="section-hdr">{title}</div>', unsafe_allow_html=True)

def hero(title: str, subtitle: str, badges: list[str] = None):
    badge_html = ""
    if badges:
        badge_html = '<div class="badge-row">' + "".join(f'<span class="hero-badge">{b}</span>' for b in badges) + "</div>"
    st.markdown(f"""
    <div class="page-hero">
        <h1>{title}</h1>
        <p>{subtitle}</p>
        {badge_html}
    </div>
    """, unsafe_allow_html=True)

def insight(title: str, body: str):
    st.markdown(f"""
    <div class="insight-card">
        <div class="ic-title">💡 {title}</div>
        <p class="ic-body">{body}</p>
    </div>
    """, unsafe_allow_html=True)

def divider():
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

def alert(kind: str, html: str):
    """kind = critical | warning | success"""
    st.markdown(f'<div class="alert-{kind}">{html}</div>', unsafe_allow_html=True)


# ── Plotly helpers ─────────────────────────────────────────────────────────────
_LAYOUT_DEFAULTS = dict(
    paper_bgcolor="white",
    plot_bgcolor="#F8FAFC",
    font=dict(family="Inter, sans-serif", color="#4A5568", size=11),
    margin=dict(l=12, r=12, t=40, b=12),
    legend=dict(bgcolor="rgba(255,255,255,0.95)", bordercolor="#E2E8F0", borderwidth=1, font_size=10),
    xaxis=dict(showgrid=True, gridcolor="#EDF2F7", linecolor="#E2E8F0", zeroline=False),
    yaxis=dict(showgrid=True, gridcolor="#EDF2F7", linecolor="#E2E8F0", zeroline=False),
)

def fmt_fig(fig, height: int = 400, title: str = None) -> go.Figure:
    upd = _LAYOUT_DEFAULTS.copy()
    upd["height"] = height
    if title:
        upd["title"] = dict(text=f"<b>{title}</b>", font=dict(size=13, color=PAN_NAVY, family="Inter"), x=0.01, y=0.97)
    fig.update_layout(**upd)
    return fig

def cluster_color_map() -> dict:
    return CLUSTER_COLORS

def gap_color_map() -> dict:
    return GAP_PALETTE

def download_csv(df: pd.DataFrame, filename: str, label: str = "⬇ Export CSV"):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"),
                       file_name=filename, mime="text/csv")
