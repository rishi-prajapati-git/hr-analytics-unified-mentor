"""
app/pages/1_🔵_Cluster_Analysis.py
────────────────────────────────────────────────────────────────────────────────
K-Means Career Trajectory Cluster Deep Dive & PCA Projection
Palo Alto Networks  |  Unified Mentor Internship  |  2026
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.icons import svg_icon
from src.utils import (
    CLUSTER_COLORS,
    divider,
    download_csv,
    empty_state_guard,
    fmt_fig,
    hero,
    load_data,
    load_models,
    render_sidebar,
    safe_pct,
    section,
    setup_page,
)

setup_page("Cluster Analysis | PAN HR Analytics")

df = load_data()
fdf = render_sidebar(df)
empty_state_guard(fdf)
models = load_models()

# ── Hero ───────────────────────────────────────────────────────────────────────
hero(
    "Career Trajectory Cluster Analysis",
    "K-Means segmentation (K=5) of employees based on promotion patterns, stagnation indices, "
    "training intensity, managerial continuity, and performance tier.",
    badges=["K-Means · K=5", "StandardScaler", "PCA 2D Validated", "Silhouette = 0.205"],
    icon_name="cluster",
)

# ── KPIs per cluster ───────────────────────────────────────────────────────────
section("Cluster Summary — Key Performance Indicators", icon_name="cluster")

summary_cols = [
    "promotion_gap_ratio",
    "role_stagnation_index",
    "training_intensity_score",
    "manager_stability",
    "YearsAtCompany",
    "MonthlyIncome",
    "JobSatisfaction",
]
summary_cols = [c for c in summary_cols if c in fdf.columns]
cluster_kpi = fdf.groupby("cluster_label")[summary_cols].mean().round(3).reset_index()

for _, row in cluster_kpi.iterrows():
    lbl = row["cluster_label"]
    cnt = int(fdf["cluster_label"].eq(lbl).sum())
    att = safe_pct((fdf[fdf["cluster_label"] == lbl]["Attrition"] == "Yes").sum(), cnt)

    with st.expander(f"{lbl}  ·  {cnt:,} employees  ·  {att:.1f}% attrition", expanded=False):
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Promo Gap Ratio", f"{row.get('promotion_gap_ratio', 0):.3f}")
        k2.metric("Stagnation Index", f"{row.get('role_stagnation_index', 0):.3f}")
        k3.metric("Training Score", f"{row.get('training_intensity_score', 0):.3f}")
        k4.metric("Mgr Stability", f"{row.get('manager_stability', 0):.3f}")
        k5.metric("Avg Tenure (yrs)", f"{row.get('YearsAtCompany', 0):.1f}")
        k6.metric("Avg Income", f"${row.get('MonthlyIncome', 0):,.0f}")

divider()

# ── Cluster Size + Attrition ───────────────────────────────────────────────────
section("Cluster Composition & Attrition Rates", icon_name="overview")
col1, col2 = st.columns(2)

with col1:
    cl_size = fdf["cluster_label"].value_counts().reset_index()
    cl_size.columns = ["Cluster", "Count"]
    cl_size["color"] = cl_size["Cluster"].map(CLUSTER_COLORS)

    fig = go.Figure(
        go.Bar(
            y=cl_size["Cluster"],
            x=cl_size["Count"],
            orientation="h",
            marker_color=cl_size["color"],
            marker_line_color="white",
            marker_line_width=1.5,
            text=cl_size["Count"],
            textposition="outside",
        )
    )
    fig.update_layout(
        xaxis_title="Number of Employees",
        yaxis_title="",
        yaxis_autorange="reversed",
        xaxis_range=[0, max(10, cl_size["Count"].max() * 1.15)],
        showlegend=False,
    )
    fmt_fig(fig, height=340, title="Employees per Career Cluster")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    cl_att = (
        fdf.groupby("cluster_label")["Attrition"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index()
    )
    cl_att.columns = ["Cluster", "Attrition Rate (%)"]
    cl_att = cl_att.sort_values("Attrition Rate (%)", ascending=False)
    cl_att["color"] = cl_att["Cluster"].map(CLUSTER_COLORS)

    fig2 = go.Figure(
        go.Bar(
            x=cl_att["Cluster"],
            y=cl_att["Attrition Rate (%)"],
            marker_color=cl_att["color"],
            marker_line_color="white",
            marker_line_width=1.5,
            text=cl_att["Attrition Rate (%)"].map("{:.1f}%".format),
            textposition="outside",
        )
    )
    fig2.update_layout(
        xaxis_tickangle=-18,
        xaxis_title="",
        yaxis_title="Attrition Rate (%)",
        showlegend=False,
        yaxis_range=[0, max(5.0, cl_att["Attrition Rate (%)"].max() * 1.25)],
    )
    fmt_fig(fig2, height=340, title="Attrition Rate per Career Cluster")
    st.plotly_chart(fig2, use_container_width=True)

divider()

# ── Radar Chart + PCA 2D Projection ────────────────────────────────────────────
section("Multi-Dimensional Profiles & PCA 2D Projection", icon_name="ml")
c_rad, c_pca = st.columns(2)

with c_rad:
    radar_cols = [
        "promotion_gap_ratio",
        "role_stagnation_index",
        "training_intensity_score",
        "manager_stability",
    ]
    radar_cols = [c for c in radar_cols if c in fdf.columns]
    if radar_cols and fdf["cluster_label"].nunique() > 0:
        cl_means = fdf.groupby("cluster_label")[radar_cols].mean()
        cl_norm = (cl_means - cl_means.min()) / (cl_means.max() - cl_means.min() + 1e-9)
        labels = [c.replace("_", " ").title() for c in radar_cols]

        fig_r = go.Figure()
        for lbl in cl_norm.index:
            vals = cl_norm.loc[lbl].tolist()
            color = CLUSTER_COLORS.get(lbl, "#607D8B")
            fillcolor = f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.12)"
            fig_r.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=labels + [labels[0]],
                    name=lbl,
                    line=dict(color=color, width=2.5),
                    fill="toself",
                    fillcolor=fillcolor,
                )
            )
        fig_r.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1], tickfont_size=9, gridcolor="#EDF2F7"),
                angularaxis=dict(tickfont_size=10),
                bgcolor="#F8FAFC",
            ),
            showlegend=True,
            legend=dict(orientation="h", y=-0.22, font_size=9),
        )
        fmt_fig(fig_r, height=460, title="Normalised Feature Radar — Career Clusters")
        st.plotly_chart(fig_r, use_container_width=True)

with c_pca:
    if "pca_1" in fdf.columns and "pca_2" in fdf.columns:
        var_info = ""
        if models.get("metrics") and "pca_explained_variance" in models["metrics"]:
            ev = models["metrics"]["pca_explained_variance"]
            var_info = f" ({sum(ev)*100:.1f}% variance)"
        fig_pca = px.scatter(
            fdf,
            x="pca_1",
            y="pca_2",
            color="cluster_label",
            color_discrete_map=CLUSTER_COLORS,
            symbol="Attrition",
            symbol_map={"Yes": "x", "No": "circle"},
            opacity=0.72,
            hover_data=["Department", "JobRole", "YearsAtCompany", "promotion_gap_ratio"],
        )
        fig_pca.update_traces(marker_size=7, marker_line_width=0.4, marker_line_color="white")
        fig_pca.update_layout(
            xaxis_title="Principal Component 1",
            yaxis_title="Principal Component 2",
            legend=dict(orientation="h", y=-0.22, font_size=9),
        )
        fmt_fig(fig_pca, height=460, title=f"PCA 2D Cluster Projection{var_info}")
        st.plotly_chart(fig_pca, use_container_width=True)

divider()

# ── Feature Box Plots ──────────────────────────────────────────────────────────
section("Feature Distribution Across Clusters", icon_name="promotion")

feat_tabs = st.tabs(
    [
        "Promotion Gap Ratio",
        "Role Stagnation Index",
        "Training Intensity",
        "Manager Stability",
        "Monthly Income",
    ]
)
feat_list = [
    "promotion_gap_ratio",
    "role_stagnation_index",
    "training_intensity_score",
    "manager_stability",
    "MonthlyIncome",
]
feat_labs = [
    "Promotion Gap Ratio",
    "Role Stagnation Index",
    "Training Intensity Score",
    "Manager Stability",
    "Monthly Income ($)",
]

for tab, feat, lab in zip(feat_tabs, feat_list, feat_labs):
    if feat not in fdf.columns:
        continue
    with tab:
        fig_b = px.box(
            fdf,
            x="cluster_label",
            y=feat,
            color="cluster_label",
            color_discrete_map=CLUSTER_COLORS,
            notched=True,
            points="outliers",
            hover_data=["Department", "JobRole"] if "Department" in fdf.columns else None,
        )
        fig_b.update_layout(xaxis_tickangle=-18, xaxis_title="", yaxis_title=lab, showlegend=False)
        fmt_fig(fig_b, height=380, title=f"{lab} Distribution by Cluster")
        st.plotly_chart(fig_b, use_container_width=True)

divider()

# ── Scatter: Promotion Gap vs. Stagnation Index ────────────────────────────────
section("2D Cluster Scatter — Promotion Gap vs. Stagnation Index", icon_name="target")

if "promotion_gap_ratio" in fdf.columns and "role_stagnation_index" in fdf.columns:
    jitter = np.random.default_rng(42).uniform(-0.01, 0.01, size=(len(fdf), 2))
    plot_df = fdf.copy()
    plot_df["pgr_j"] = plot_df["promotion_gap_ratio"] + jitter[:, 0]
    plot_df["rsi_j"] = plot_df["role_stagnation_index"] + jitter[:, 1]

    fig_s = px.scatter(
        plot_df,
        x="pgr_j",
        y="rsi_j",
        color="cluster_label",
        color_discrete_map=CLUSTER_COLORS,
        symbol="Attrition",
        symbol_map={"Yes": "x", "No": "circle"},
        opacity=0.72,
        size_max=10,
        hover_data=["Department", "JobRole", "YearsAtCompany", "MonthlyIncome"],
    )
    fig_s.update_traces(marker_size=7, marker_line_width=0.4, marker_line_color="white")
    fmt_fig(fig_s, height=460, title="Cluster Scatter: Promotion Gap vs. Role Stagnation (x = Attrition)")
    fig_s.update_layout(xaxis_title="Promotion Gap Ratio", yaxis_title="Role Stagnation Index")
    st.plotly_chart(fig_s, use_container_width=True)

divider()

# ── Summary Table ──────────────────────────────────────────────────────────────
section("Full Cluster Summary Table", icon_name="book")
full_summary = (
    fdf.groupby("cluster_label")
    .agg(
        Employees=("cluster_label", "count"),
        Attrition_Rate=("Attrition_num", lambda x: f"{x.mean() * 100:.1f}%"),
        Avg_Promo_Gap=("promotion_gap_ratio", "mean"),
        Avg_Stagnation=("role_stagnation_index", "mean"),
        Avg_Training=("training_intensity_score", "mean"),
        Avg_Mgr_Stability=("manager_stability", "mean"),
        Avg_Tenure_yrs=("YearsAtCompany", "mean"),
        Avg_Income=("MonthlyIncome", "mean"),
        High_Gap_Count=("promotion_gap_score", lambda x: (x == "High").sum()),
    )
    .round(3)
    .reset_index()
)
full_summary.columns = [
    "Cluster",
    "# Employees",
    "Attrition Rate",
    "Avg Promo Gap",
    "Avg Stagnation",
    "Avg Training",
    "Avg Mgr Stability",
    "Avg Tenure (yrs)",
    "Avg Income ($)",
    "High-Gap Count",
]
st.dataframe(full_summary, use_container_width=True)

c_dl, _ = st.columns([1.4, 5])
with c_dl:
    download_csv(full_summary, "cluster_summary.csv", "Export Cluster Summary")

divider()

# ── Cluster Definitions (Centroid-Verified) ────────────────────────────────────
section("Cluster Business Definitions (Centroid-Verified)", icon_name="spark")
DEFS = {
    "Fast-Track Performers": (
        "spark",
        "#457B9D",
        "Core mid-tenure contributors (avg 6.3 yrs) with very low promotion gap (0.102) and strong progression. "
        "Attrition sits at 11.2% — retain via stretch assignments and leadership succession tracks.",
    ),
    "Early-Career Explorers": (
        "pulse",
        "#F4A261",
        "Recently hired employees (< 1 yr avg tenure) with high onboarding training intensity (1.813) and minimal "
        "manager continuity (0.020). Highest attrition cluster at 33.2% — requires structured 90-day mentoring shields.",
    ),
    "Stable Long-Term Contributors": (
        "retention",
        "#00A878",
        "Senior veterans averaging 20.0 years tenure, Job Level 4.0, and $14,875 monthly income. "
        "Lowest attrition (10.1%), though training intensity is low (0.156) — engage as mentors and strategic advisors.",
    ),
    "Promotion-Stalled Employees": (
        "promotion",
        "#FA4616",
        "Employees averaging 6.3 years tenure but 4.8 years since last promotion (gap ratio 0.653, stagnation 0.644). "
        "Elevated attrition at 18.8% — primary target for structured promotion roadmaps and IDPs.",
    ),
    "High-Risk Stagnation Profiles": (
        "risk",
        "#7C3AED",
        "Top-rated performers (100% PerformanceRating 4.0) averaging 7.2 years tenure with elevated role stagnation "
        "(0.576) and moderate promotion delay. High-impact flight risk if top performance goes unrewarded.",
    ),
}

for cluster, (ic_name, color, desc) in DEFS.items():
    cnt = int(fdf["cluster_label"].eq(cluster).sum())
    att = safe_pct((fdf[fdf["cluster_label"] == cluster]["Attrition"] == "Yes").sum(), cnt)
    st.markdown(
        f"""
        <div class="insight-card" style="border-left:5px solid {color};">
            <div class="ic-title" style="color:{color};">
                {svg_icon(ic_name, color, 17)}
                <span>{cluster}</span>
                <span style="color:#6B7280;font-weight:400;font-size:0.82rem;margin-left:10px;">
                    {cnt:,} employees &nbsp;·&nbsp; {att:.1f}% attrition
                </span>
            </div>
            <p class="ic-body">{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
