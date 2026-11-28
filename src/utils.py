"""
src/utils.py
────────────────────────────────────────────────────────────────────────────────
Shared utilities, design system, custom SVG branding, sidebar features,
cached data/model loaders, and Plotly helpers for PAN HR Analytics Dashboard.
Author : Rishi Prajapati  |  Program : Unified Mentor Internship  |  2026
────────────────────────────────────────────────────────────────────────────────
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.icons import brand_logo_svg, svg_icon

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
SRC_DIR = os.path.join(BASE_DIR, "src")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
LOGO_PNG = os.path.join(ASSETS_DIR, "pan_hr_logo.png")
FAVICON_PNG = os.path.join(ASSETS_DIR, "favicon.png")

# ── Brand / Color System ───────────────────────────────────────────────────────
PAN_NAVY = "#0f2244"
PAN_ORANGE = "#FA4616"

COLORS = {
    "primary": PAN_NAVY,
    "accent": PAN_ORANGE,
    "success": "#00A878",
    "warning": "#F4A261",
    "danger": "#E63946",
    "info": "#457B9D",
    "purple": "#7C3AED",
    "teal": "#0097A7",
    "bg": "#F4F6FB",
    "card": "#FFFFFF",
    "text": "#1A202C",
    "muted": "#6B7280",
    "border": "#E2E8F0",
}

CLUSTER_NAMES = {
    0: "Fast-Track Performers",
    1: "Early-Career Explorers",
    2: "Stable Long-Term Contributors",
    3: "Promotion-Stalled Employees",
    4: "High-Risk Stagnation Profiles",
}

CLUSTER_COLORS = {
    "Fast-Track Performers": "#457B9D",
    "Early-Career Explorers": "#F4A261",
    "Stable Long-Term Contributors": "#00A878",
    "Promotion-Stalled Employees": "#FA4616",
    "High-Risk Stagnation Profiles": "#7C3AED",
}

GAP_PALETTE = {"High": "#E63946", "Medium": "#F4A261", "Low": "#00A878"}
RISK_PALETTE = {"High Risk": "#E63946", "Medium Risk": "#F4A261", "Low Risk": "#00A878"}
GAP_SCALE = ["#00A878", "#F4A261", "#E63946"]
PLOTLY_TEMPLATE = "plotly_white"


# ── Safe Math Helpers ──────────────────────────────────────────────────────────
def safe_pct(numerator: float, denominator: float, default: float = 0.0) -> float:
    return (float(numerator) / float(denominator) * 100.0) if denominator else default


def safe_mean(series: pd.Series, default: float = 0.0) -> float:
    if series is None or len(series) == 0:
        return default
    val = series.mean()
    return default if pd.isna(val) else float(val)


def empty_state_guard(fdf: pd.DataFrame) -> None:
    if len(fdf) == 0:
        st.warning(
            "No employees match the active sidebar filter combination. "
            "Use **Reset Filters** in the sidebar to restore the full workforce view."
        )
        st.stop()


# ── Data & Model Loading ───────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading workforce intelligence data…")
def load_data() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "hr_final_scored.csv")
    if not os.path.exists(path):
        st.error("Processed data not found. Run `python run_pipeline.py` first.")
        st.stop()
    df = pd.read_csv(path)
    if "Attrition_num" not in df.columns:
        df["Attrition_num"] = df["Attrition"].map({"Yes": 1, "No": 0})
    if "cluster_label" not in df.columns:
        df["cluster_label"] = df.get("cluster", 0).map(CLUSTER_NAMES)
    if "action_priority_score" not in df.columns:
        df["action_priority_score"] = (
            df["promotion_gap_ratio"] * 0.40
            + df["role_stagnation_index"] * 0.30
            + ((4 - df["JobSatisfaction"]) / 4.0) * 0.20
            + (1 - df["manager_stability"]) * 0.10
        ).round(4)
    return df


@st.cache_resource(show_spinner="Loading trained ML models…")
def load_models() -> dict:
    artifacts = {
        "scaler": "scaler.pkl",
        "pca": "pca_model.pkl",
        "kmeans": "kmeans_model.pkl",
        "rf": "rf_attrition_model.pkl",
        "rf_features": "rf_feature_names.pkl",
        "encoders": "rf_encoders.pkl",
        "metrics": "rf_metrics.pkl",
    }
    loaded = {}
    for key, fname in artifacts.items():
        fpath = os.path.join(SRC_DIR, fname)
        loaded[key] = joblib.load(fpath) if os.path.exists(fpath) else None
    return loaded


# ── CSS Injection ──────────────────────────────────────────────────────────────
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(165deg, #071224 0%, #0f2244 45%, #162d55 100%) !important;
    border-right: 1px solid rgba(250,70,22,0.28);
}
[data-testid="stSidebar"] * { color: #d1dde9 !important; }
[data-testid="stSidebar"] .stSelectbox label {
    color: #94a3b8 !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
    background-color: rgba(255,255,255,0.06) !important;
    border-color: rgba(255,255,255,0.14) !important;
    border-radius: 9px !important;
}
[data-testid="stSidebar"] .stButton button,
[data-testid="stSidebar"] .stDownloadButton button {
    background: rgba(250,70,22,0.16) !important;
    border: 1px solid rgba(250,70,22,0.45) !important;
    color: #ffffff !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: 0.8rem !important;
    width: 100%;
    transition: all .18s ease;
}
[data-testid="stSidebar"] .stButton button:hover,
[data-testid="stSidebar"] .stDownloadButton button:hover {
    background: #FA4616 !important;
    border-color: #FA4616 !important;
}
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.09) !important; }
[data-testid="stSidebarNav"] { background: transparent !important; padding-top: 0.25rem !important; }
[data-testid="stSidebarNav"] a {
    color: #9bb3cb !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
    border-radius: 9px !important;
    margin: 2px 6px !important;
    padding: 6px 10px !important;
    transition: background .15s ease, color .15s ease;
}
[data-testid="stSidebarNav"] a:hover,
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: linear-gradient(90deg, rgba(250,70,22,0.22), rgba(250,70,22,0.08)) !important;
    color: #ffffff !important;
    border-left: 3px solid #FA4616 !important;
    font-weight: 600 !important;
}

.sb-brand-card {
    background: linear-gradient(135deg, rgba(255,255,255,0.07), rgba(250,70,22,0.10));
    border: 1px solid rgba(250,70,22,0.35);
    border-radius: 14px;
    padding: 12px 14px;
    display: flex;
    align-items: center;
    gap: 11px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.22);
    margin-bottom: 6px;
}
.sb-brand-title { font-size: 0.96rem; font-weight: 800; color: #ffffff !important; letter-spacing: 0.03em; line-height: 1.2; }
.sb-brand-sub   { font-size: 0.66rem; font-weight: 600; color: #FA4616 !important; letter-spacing: 0.09em; text-transform: uppercase; margin-top: 2px; }
.sb-sec-label {
    display: flex; align-items: center; gap: 7px;
    color: #94a3b8 !important; font-size: 0.72rem !important;
    font-weight: 700 !important; letter-spacing: 0.09em;
    text-transform: uppercase; margin: 4px 0 8px 0;
}
.sb-stat-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px;
}
.sb-mini-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 10px;
    padding: 8px 10px;
}
.sb-mini-val { font-size: 1.02rem; font-weight: 800; color: #ffffff !important; margin-top: 2px; }
.sb-mini-lbl { font-size: 0.66rem; color: #8fa8c0 !important; display: flex; align-items: center; gap: 5px; }
.sb-model-card {
    background: rgba(0,168,120,0.08);
    border: 1px solid rgba(0,168,120,0.28);
    border-radius: 11px;
    padding: 10px 12px;
    font-size: 0.73rem;
    line-height: 1.75;
}
.sb-dot-live {
    display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    background: #34D399; margin-right: 6px; box-shadow: 0 0 6px #34D399;
}

/* ── Main area ── */
.main .block-container {
    padding-top: 1.4rem;
    padding-bottom: 3rem;
    max-width: 1440px;
}

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 1px 6px rgba(15,34,68,0.07);
    transition: transform .18s ease, box-shadow .18s ease;
    border-top: 3px solid #FA4616;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(15,34,68,0.13);
}
[data-testid="stMetricValue"]  { font-size: 1.85rem !important; font-weight: 800 !important; color: #0f2244 !important; }
[data-testid="stMetricLabel"]  { font-size: 0.72rem !important; font-weight: 600 !important; color: #6B7280 !important; text-transform: uppercase; letter-spacing: 0.06em; }
[data-testid="stMetricDelta"]  { font-size: 0.80rem !important; font-weight: 600 !important; }

/* ── Section header ── */
.section-hdr {
    display: flex;
    align-items: center;
    gap: 10px;
    background: linear-gradient(90deg, #0f2244, #1a3360);
    color: white;
    padding: 11px 20px;
    border-radius: 10px;
    font-size: 0.92rem;
    font-weight: 600;
    margin-bottom: 14px;
    border-left: 4px solid #FA4616;
    letter-spacing: 0.025em;
}

/* ── Page hero ── */
.page-hero {
    background: linear-gradient(135deg, #0f2244 0%, #1e4080 60%, #243d6e 100%);
    border-radius: 16px;
    padding: 26px 32px;
    margin-bottom: 24px;
    border-bottom: 4px solid #FA4616;
    box-shadow: 0 10px 40px rgba(15,34,68,0.22);
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
}
.page-hero::after {
    content: '';
    position: absolute;
    top: -40px; right: -40px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(250,70,22,0.18) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}
.page-hero h1 { color: white !important; margin: 0 0 8px 0; font-size: 1.7rem; font-weight: 800; line-height: 1.25; }
.page-hero p  { color: #a9bfd6 !important; margin: 0; font-size: 0.92rem; line-height: 1.6; }
.page-hero .badge-row { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.hero-badge {
    background: rgba(250,70,22,0.18);
    color: #FF8A65 !important;
    border: 1px solid rgba(250,70,22,0.40);
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.74rem;
    font-weight: 600;
}
.hero-logo-box {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 16px;
    padding: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    z-index: 1;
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
.insight-card .ic-title {
    font-size: 0.89rem; font-weight: 700; color: #0f2244;
    margin-bottom: 6px; display: flex; align-items: center; gap: 8px;
}
.insight-card .ic-body { font-size: 0.84rem; color: #4A5568; line-height: 1.65; margin: 0; }

/* ── Alert banners ── */
.alert-critical { background:#FFF5F5; border:1px solid #FEB2B2; border-left:5px solid #E63946; padding:14px 18px; border-radius:10px; margin-bottom:10px; color:#1A202C !important; }
.alert-warning  { background:#FFFBEB; border:1px solid #FCD34D; border-left:5px solid #F4A261; padding:14px 18px; border-radius:10px; margin-bottom:10px; color:#1A202C !important; }
.alert-success  { background:#F0FFF4; border:1px solid #9AE6B4; border-left:5px solid #00A878; padding:14px 18px; border-radius:10px; margin-bottom:10px; color:#1A202C !important; }

/* ── Cluster badge ── */
.cl-badge { display:inline-block; padding:3px 11px; border-radius:20px; font-size:0.75rem; font-weight:600; color:white; }

/* ── Misc ── */
#MainMenu, footer, .css-1lsmgbg { visibility: hidden; }
.divider { height:2px; background:linear-gradient(90deg,#FA4616,transparent); border-radius:2px; margin:20px 0; }
</style>
"""


def setup_page(page_title: str, layout: str = "wide") -> None:
    """Configure page title, brand favicon, sidebar logo, and global CSS."""
    icon = FAVICON_PNG if os.path.exists(FAVICON_PNG) else "📊"
    st.set_page_config(
        page_title=page_title,
        page_icon=icon,
        layout=layout,
        initial_sidebar_state="expanded",
    )
    if os.path.exists(LOGO_PNG):
        try:
            st.logo(LOGO_PNG, icon_image=FAVICON_PNG if os.path.exists(FAVICON_PNG) else LOGO_PNG)
        except Exception:
            pass
    apply_styles()


def apply_styles() -> None:
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────
def _reset_filters() -> None:
    for key, val in [
        ("flt_dept", "All Departments"),
        ("flt_cluster", "All Clusters"),
        ("flt_gap", "All Risk Levels"),
        ("flt_level", "All Levels"),
        ("flt_ot", "All Overtime"),
        ("flt_att", "All Statuses"),
    ]:
        st.session_state[key] = val


def render_sidebar(df: pd.DataFrame) -> pd.DataFrame:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sb-brand-card">
                {brand_logo_svg(40)}
                <div>
                    <div class="sb-brand-title">PAN <span style="color:#FA4616;">HR</span> Analytics</div>
                    <div class="sb-brand-sub">Workforce Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Side Features Quick-Icon Strip
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-around;align-items:center;
                        background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);
                        border-radius:10px;padding:7px 6px;margin:6px 0 4px 0;">
                <span title="Executive Overview">{svg_icon("overview", "#60A5FA", 15)}</span>
                <span title="Cluster Analysis">{svg_icon("cluster", "#34D399", 15)}</span>
                <span title="Promotion Gap Monitor">{svg_icon("promotion", "#F4A261", 15)}</span>
                <span title="Retention Panel">{svg_icon("retention", "#FA4616", 15)}</span>
                <span title="Managerial Insights">{svg_icon("managerial", "#A78BFA", 15)}</span>
                <span title="ML Attrition Predictor">{svg_icon("ml", "#38BDF8", 15)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown(
            f'<div class="sb-sec-label">{svg_icon("filter", "#FA4616", 14)} Global Workforce Filters</div>',
            unsafe_allow_html=True,
        )

        dept_opts = ["All Departments"] + sorted(df["Department"].unique().tolist())
        cluster_opts = ["All Clusters"] + sorted(df["cluster_label"].dropna().unique().tolist())
        gap_opts = ["All Risk Levels", "High", "Medium", "Low"]
        level_opts = ["All Levels"] + [str(l) for l in sorted(df["JobLevel"].unique().tolist())]
        ot_opts = ["All Overtime", "Yes", "No"]
        att_opts = ["All Statuses", "Yes", "No"]

        sel_dept = st.selectbox("Department", dept_opts, key="flt_dept")
        sel_cluster = st.selectbox("Career Cluster", cluster_opts, key="flt_cluster")
        sel_gap = st.selectbox("Promotion Risk", gap_opts, key="flt_gap")
        sel_level = st.selectbox("Job Level", level_opts, key="flt_level")
        sel_ot = st.selectbox("Overtime Status", ot_opts, key="flt_ot")
        sel_att = st.selectbox("Attrition Status", att_opts, key="flt_att")

        st.button("Reset Filters", on_click=_reset_filters, use_container_width=True)

        fdf = df.copy()
        if sel_dept not in ("All Departments", "All"):
            fdf = fdf[fdf["Department"] == sel_dept]
        if sel_cluster not in ("All Clusters", "All"):
            fdf = fdf[fdf["cluster_label"] == sel_cluster]
        if sel_gap not in ("All Risk Levels", "All"):
            fdf = fdf[fdf["promotion_gap_score"] == sel_gap]
        if sel_level not in ("All Levels", "All"):
            fdf = fdf[fdf["JobLevel"].astype(str) == sel_level]
        if sel_ot != "All Overtime" and "OverTime" in fdf.columns:
            fdf = fdf[fdf["OverTime"] == sel_ot]
        if sel_att != "All Statuses":
            fdf = fdf[fdf["Attrition"] == sel_att]

        st.markdown("---")
        st.markdown(
            f'<div class="sb-sec-label">{svg_icon("pulse", "#FA4616", 14)} Live Cohort Pulse</div>',
            unsafe_allow_html=True,
        )

        pct = safe_pct(len(fdf), len(df))
        att_pct = safe_pct((fdf["Attrition"] == "Yes").sum(), len(fdf))
        high_gap_cnt = int((fdf["promotion_gap_score"] == "High").sum())
        ret_cnt = int(fdf["retention_opportunity"].sum()) if "retention_opportunity" in fdf.columns else 0
        ml_high_cnt = (
            int((fdf["attrition_risk_category"] == "High Risk").sum())
            if "attrition_risk_category" in fdf.columns
            else 0
        )

        st.markdown(
            f"""
            <div style="background:rgba(250,70,22,0.10);border:1px solid rgba(250,70,22,0.28);border-radius:11px;padding:12px;text-align:center;">
                <div style="font-size:1.55rem;font-weight:800;color:#FA4616 !important;line-height:1.1;">{len(fdf):,}</div>
                <div style="font-size:0.71rem;color:#9bb3cb !important;margin-top:3px;">of {len(df):,} employees ({pct:.1f}%)</div>
                <div style="background:rgba(255,255,255,0.12);border-radius:6px;height:6px;margin-top:9px;overflow:hidden;">
                    <div style="background:#FA4616;height:6px;width:{pct:.0f}%;border-radius:6px;"></div>
                </div>
                <div class="sb-stat-grid">
                    <div class="sb-mini-card">
                        <div class="sb-mini-lbl">{svg_icon("risk", "#F87171", 12)} Attrition</div>
                        <div class="sb-mini-val">{att_pct:.1f}%</div>
                    </div>
                    <div class="sb-mini-card">
                        <div class="sb-mini-lbl">{svg_icon("promotion", "#FBBF24", 12)} High Gap</div>
                        <div class="sb-mini-val">{high_gap_cnt:,}</div>
                    </div>
                    <div class="sb-mini-card">
                        <div class="sb-mini-lbl">{svg_icon("retention", "#34D399", 12)} Retain Opp</div>
                        <div class="sb-mini-val">{ret_cnt:,}</div>
                    </div>
                    <div class="sb-mini-card">
                        <div class="sb-mini-lbl">{svg_icon("ml", "#60A5FA", 12)} ML Risk</div>
                        <div class="sb-mini-val">{ml_high_cnt:,}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown(
            f'<div class="sb-sec-label">{svg_icon("ml", "#34D399", 14)} Active ML Models</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="sb-model-card">
                <div><span class="sb-dot-live"></span><b>K-Means</b> · K=5 Segments</div>
                <div><span class="sb-dot-live"></span><b>Random Forest</b> · AUC 0.798</div>
                <div><span class="sb-dot-live"></span><b>PCA + Scaler</b> · 9 Features</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("")
        if len(fdf) > 0:
            st.download_button(
                "Export Filtered Cohort CSV",
                fdf.to_csv(index=False).encode("utf-8"),
                file_name="filtered_hr_cohort.csv",
                mime="text/csv",
                key="sb_export_csv",
            )

        st.markdown("---")
        st.markdown(
            """
            <div style="color:#6c88a5;font-size:0.71rem;text-align:center;line-height:1.85;">
                <b style="color:#9bb3cb;">Dataset</b> · IBM HR Attrition (1,470)<br>
                <b style="color:#9bb3cb;">Author</b> · Rishi Prajapati<br>
                <b style="color:#9bb3cb;">Org</b> · Palo Alto Networks<br>
                <b style="color:#9bb3cb;">Program</b> · Unified Mentor · 2026
            </div>
            """,
            unsafe_allow_html=True,
        )

    return fdf


# ── Layout helpers ─────────────────────────────────────────────────────────────
def section(title: str, icon_name: str = None) -> None:
    icon_html = svg_icon(icon_name, "#FA4616", 17) if icon_name else ""
    st.markdown(f'<div class="section-hdr">{icon_html}<span>{title}</span></div>', unsafe_allow_html=True)


def hero(title: str, subtitle: str, badges: list[str] = None, icon_name: str = None, show_logo: bool = True) -> None:
    badge_html = ""
    if badges:
        badge_html = (
            '<div class="badge-row">'
            + "".join(f'<span class="hero-badge">{b}</span>' for b in badges)
            + "</div>"
        )
    logo_block = ""
    if show_logo:
        inner_svg = brand_logo_svg(56) if not icon_name else brand_logo_svg(54)
        logo_block = f'<div class="hero-logo-box">{inner_svg}</div>'
    st.markdown(
        f"""
        <div class="page-hero">
            <div style="z-index:1;">
                <h1>{title}</h1>
                <p>{subtitle}</p>
                {badge_html}
            </div>
            {logo_block}
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight(title: str, body: str, icon_name: str = "spark") -> None:
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="ic-title">{svg_icon(icon_name, "#FA4616", 16)}<span>{title}</span></div>
            <p class="ic-body">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def divider() -> None:
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


def alert(kind: str, html: str) -> None:
    """kind = critical | warning | success"""
    st.markdown(f'<div class="alert-{kind}">{html}</div>', unsafe_allow_html=True)


# ── Plotly helpers ─────────────────────────────────────────────────────────────
_LAYOUT_DEFAULTS = dict(
    paper_bgcolor="white",
    plot_bgcolor="#F8FAFC",
    font=dict(family="Inter, sans-serif", color="#4A5568", size=11),
    margin=dict(l=12, r=12, t=44, b=12),
    legend=dict(bgcolor="rgba(255,255,255,0.95)", bordercolor="#E2E8F0", borderwidth=1, font_size=10),
    xaxis=dict(showgrid=True, gridcolor="#EDF2F7", linecolor="#E2E8F0", zeroline=False),
    yaxis=dict(showgrid=True, gridcolor="#EDF2F7", linecolor="#E2E8F0", zeroline=False),
)


def fmt_fig(fig: go.Figure, height: int = 400, title: str = None) -> go.Figure:
    upd = _LAYOUT_DEFAULTS.copy()
    upd["height"] = height
    if title:
        upd["title"] = dict(
            text=f"<b>{title}</b>",
            font=dict(size=13, color=PAN_NAVY, family="Inter"),
            x=0.01,
            y=0.97,
        )
    fig.update_layout(**upd)
    return fig


def cluster_color_map() -> dict:
    return CLUSTER_COLORS


def gap_color_map() -> dict:
    return GAP_PALETTE


def download_csv(df: pd.DataFrame, filename: str, label: str = "Export CSV") -> None:
    st.download_button(
        label,
        df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )
