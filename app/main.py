"""
app/main.py  ·  Executive Overview
────────────────────────────────────────────────────────────────────────────────
Career Progression & Promotion Gap Analysis — Retention Optimization Dashboard
Palo Alto Networks  |  Unified Mentor Internship  |  Rishi Prajapati  |  2026
────────────────────────────────────────────────────────────────────────────────
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.utils import (
    load_data, apply_styles, render_sidebar,
    section, hero, insight, divider, alert,
    fmt_fig, CLUSTER_COLORS, GAP_PALETTE,
    PAN_NAVY, PAN_ORANGE, download_csv,
)

# ── Page config ────────────────────────────────────────────────────────────────
# st.set_page_config(
#     page_title="HR Analytics | Palo Alto Networks",
#     page_icon="📊",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )
st.set_page_config(
    page_title="📊 Overview",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_styles()

# ── Data ───────────────────────────────────────────────────────────────────────
df  = load_data()
fdf = render_sidebar(df)

# ── Hero ───────────────────────────────────────────────────────────────────────
hero(
    "🔒 Career Progression & Promotion Gap Analysis",
    "Retention Optimization Dashboard · Palo Alto Networks  ·  Unified Mentor Internship",
    badges=["K-Means Clustering", "Promotion Gap Analysis", "Retention Intelligence", "Workforce Segmentation"],
)

# ── KPI Row 1 ──────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
att_rate  = (fdf["Attrition"] == "Yes").mean() * 100
all_att   = (df["Attrition"]  == "Yes").mean() * 100
high_risk = (fdf["promotion_gap_score"] == "High").sum()
ret_opp   = fdf["retention_opportunity"].sum() if "retention_opportunity" in fdf.columns else 0
train_nd  = fdf["training_need"].sum() if "training_need" in fdf.columns else 0

c1.metric("👥 Total Employees",      f"{len(fdf):,}",       f"{len(fdf)-len(df):+,} vs. total")
c2.metric("📉 Attrition Rate",       f"{att_rate:.1f}%",    f"{att_rate-all_att:+.1f}% vs. org avg")
c3.metric("⚠️ High-Risk Stagnation", f"{high_risk:,}")
c4.metric("🛡️ Retention Opps",       f"{ret_opp:,}")
c5.metric("📚 Need Training",        f"{train_nd:,}")

st.markdown("<br>", unsafe_allow_html=True)

# ── KPI Row 2 ──────────────────────────────────────────────────────────────────
c6, c7, c8, c9, c10 = st.columns(5)
c6.metric("🔵 Career Clusters",        f"{fdf['cluster_label'].nunique()}")
c7.metric("📅 Avg Promotion Gap",      f"{fdf['YearsSinceLastPromotion'].mean():.1f} yrs")
c8.metric("🏢 Avg Company Tenure",     f"{fdf['YearsAtCompany'].mean():.1f} yrs")
c9.metric("💰 Avg Monthly Income",     f"${fdf['MonthlyIncome'].mean():,.0f}")
c10.metric("😊 Avg Job Satisfaction",  f"{fdf['JobSatisfaction'].mean():.2f} / 4")

divider()

# ── Charts Row A ───────────────────────────────────────────────────────────────
section("📊 Workforce Composition at a Glance")
ca1, ca2, ca3 = st.columns([1.1, 1.1, 1.8])

with ca1:
    # Attrition donut
    att_cnt = fdf["Attrition"].value_counts().reset_index()
    att_cnt.columns = ["Status", "Count"]
    fig = px.pie(att_cnt, names="Status", values="Count",
                 hole=0.62,
                 color="Status",
                 color_discrete_map={"Yes": "#E63946", "No": "#00A878"})
    fig.update_traces(textposition="outside", textinfo="percent+label",
                      marker=dict(line=dict(color="white", width=2)))
    fig.add_annotation(text=f"<b>{att_rate:.1f}%</b><br><span style='font-size:10px'>Attrition</span>",
                       x=0.5, y=0.5, font_size=16, showarrow=False)
    fmt_fig(fig, height=310, title="Overall Attrition")
    st.plotly_chart(fig, use_container_width=True)

with ca2:
    # Gap score donut
    gap_cnt = fdf["promotion_gap_score"].value_counts().reindex(["High","Medium","Low"], fill_value=0).reset_index()
    gap_cnt.columns = ["Score","Count"]
    fig2 = px.pie(gap_cnt, names="Score", values="Count",
                  hole=0.62,
                  color="Score",
                  color_discrete_map=GAP_PALETTE)
    fig2.update_traces(textposition="outside", textinfo="percent+label",
                       marker=dict(line=dict(color="white", width=2)))
    high_pct = fdf["promotion_gap_score"].eq("High").mean()*100
    fig2.add_annotation(text=f"<b>{high_pct:.0f}%</b><br><span style='font-size:10px'>High Risk</span>",
                        x=0.5, y=0.5, font_size=16, showarrow=False)
    fmt_fig(fig2, height=310, title="Promotion Gap Score")
    st.plotly_chart(fig2, use_container_width=True)

with ca3:
    # Cluster sunburst
    sun_df = (
        fdf.groupby(["cluster_label", "Department"])
           .size().reset_index(name="Count")
    )
    fig3 = px.sunburst(sun_df,
                       path=["cluster_label","Department"],
                       values="Count",
                       color="cluster_label",
                       color_discrete_map=CLUSTER_COLORS)
    fig3.update_traces(textfont_size=11, insidetextorientation="radial")
    fmt_fig(fig3, height=310, title="Cluster × Department Breakdown")
    st.plotly_chart(fig3, use_container_width=True)

divider()

# ── Charts Row B ───────────────────────────────────────────────────────────────
section("📈 Attrition & Stagnation Diagnostics")
cb1, cb2 = st.columns(2)

with cb1:
    # Attrition by dept — grouped bar
    dept_att = (
        fdf.groupby(["Department", "Attrition"]).size()
           .reset_index(name="Count")
    )
    fig4 = px.bar(dept_att, x="Department", y="Count", color="Attrition",
                  barmode="group",
                  color_discrete_map={"Yes": "#E63946", "No": "#00A878"},
                  text="Count")
    fig4.update_traces(textposition="outside", textfont_size=10,
                       marker_line_color="white", marker_line_width=1.2)
    fmt_fig(fig4, height=340, title="Attrition Count by Department")
    st.plotly_chart(fig4, use_container_width=True)

with cb2:
    # Avg promotion gap by cluster — horizontal bar
    cl_gap = (
        fdf.groupby("cluster_label")["promotion_gap_ratio"]
           .mean().reset_index()
           .sort_values("promotion_gap_ratio", ascending=True)
    )
    cl_gap["color"] = cl_gap["cluster_label"].map(CLUSTER_COLORS)
    fig5 = go.Figure(go.Bar(
        x=cl_gap["promotion_gap_ratio"],
        y=cl_gap["cluster_label"],
        orientation="h",
        marker_color=cl_gap["color"],
        marker_line_color="white",
        marker_line_width=1.2,
        text=cl_gap["promotion_gap_ratio"].map("{:.3f}".format),
        textposition="outside",
    ))
    fmt_fig(fig5, height=340, title="Avg Promotion Gap Ratio by Cluster")
    fig5.update_layout(xaxis_title="Promotion Gap Ratio", yaxis_title="")
    st.plotly_chart(fig5, use_container_width=True)

divider()

# ── Charts Row C ───────────────────────────────────────────────────────────────
section("🕵️ Stagnation Intelligence — Feature Relationships")
cc1, cc2 = st.columns(2)

with cc1:
    # Scatter: Years at company vs promo gap, colored by attrition
    fig6 = px.scatter(fdf,
                      x="YearsAtCompany", y="promotion_gap_ratio",
                      color="Attrition",
                      color_discrete_map={"Yes": "#E63946", "No": "#00A878"},
                      symbol="promotion_gap_score",
                      size="MonthlyIncome", size_max=14,
                      hover_data=["Department","JobRole","cluster_label"],
                      opacity=0.7)
    fmt_fig(fig6, height=360, title="Tenure vs. Promotion Gap — Colored by Attrition")
    fig6.update_layout(xaxis_title="Years at Company", yaxis_title="Promotion Gap Ratio")
    st.plotly_chart(fig6, use_container_width=True)

with cc2:
    # Box: Monthly income by cluster
    order = list(CLUSTER_COLORS.keys())
    fig7 = px.box(fdf, x="cluster_label", y="MonthlyIncome",
                  color="cluster_label",
                  color_discrete_map=CLUSTER_COLORS,
                  category_orders={"cluster_label": order},
                  notched=True,
                  points="outliers")
    fig7.update_layout(xaxis_tickangle=-20, xaxis_title="", yaxis_title="Monthly Income ($)",
                       showlegend=False)
    fmt_fig(fig7, height=360, title="Income Distribution by Career Cluster")
    st.plotly_chart(fig7, use_container_width=True)

divider()

# ── Risk Scorecard ──────────────────────────────────────────────────────────────
section("🎯 Cluster Risk Scorecard")

risk_df = (
    fdf.groupby("cluster_label").agg(
        Employees          = ("cluster_label", "count"),
        Attrition_Rate_Pct = ("Attrition_num", lambda x: x.mean() * 100),
        Avg_Promo_Gap      = ("promotion_gap_ratio", "mean"),
        Avg_Stagnation     = ("role_stagnation_index", "mean"),
        Avg_Mgr_Stability  = ("manager_stability", "mean"),
        High_Risk_Count    = ("promotion_gap_score", lambda x: (x == "High").sum()),
        Retention_Opps     = ("retention_opportunity", "sum"),
    ).round(3).reset_index()
)
risk_df.columns = [
    "Career Cluster", "Employees", "Attrition Rate (%)",
    "Avg Promo Gap", "Avg Stagnation Idx", "Avg Mgr Stability",
    "High-Risk Count", "Retention Opps"
]
risk_df = risk_df.sort_values("Attrition Rate (%)", ascending=False)

st.dataframe(
    risk_df.style
        .background_gradient(subset=["Attrition Rate (%)", "Avg Promo Gap", "Avg Stagnation Idx"], cmap="RdYlGn_r")
        .background_gradient(subset=["Avg Mgr Stability"], cmap="RdYlGn")
        .format({"Attrition Rate (%)": "{:.1f}%", "Avg Promo Gap": "{:.3f}",
                 "Avg Stagnation Idx": "{:.3f}", "Avg Mgr Stability": "{:.3f}"}),
    use_container_width=True
)
col_dl, _ = st.columns([1, 4])
with col_dl:
    download_csv(risk_df, "cluster_risk_scorecard.csv", "⬇ Export Scorecard")

divider()

# ── Insight Banners ────────────────────────────────────────────────────────────
section("💡 Executive Insights")
ia, ib, ic = st.columns(3)

with ia:
    alert("critical", f"""
    <b>⚠️ Critical Stagnation Pool</b><br>
    <b>{high_risk:,}</b> employees ({high_risk/len(fdf)*100:.1f}%) carry a <b>High</b> promotion gap score,
    indicating both career stagnation and elevated attrition risk. Immediate intervention pathways are recommended.
    """)
with ib:
    med_risk = (fdf["promotion_gap_score"] == "Medium").sum()
    alert("warning", f"""
    <b>📋 Emerging Risk Segment</b><br>
    <b>{med_risk:,}</b> employees are showing moderate stagnation signals. Without proactive career
    path clarification, this segment is likely to migrate into the high-risk tier within 6–12 months.
    """)
with ic:
    alert("success", f"""
    <b>🛡️ Actionable Retention Window</b><br>
    <b>{ret_opp:,}</b> employees are currently retained <i>and</i> satisfied, yet stagnation-stalled —
    the ideal cohort for fast-track promotions, stretch assignments, or lateral moves.
    """)

divider()

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#9CA3AF; font-size:0.78rem; padding:10px 0 4px 0;">
    Career Progression & Promotion Gap Analysis &nbsp;·&nbsp; Palo Alto Networks &nbsp;·&nbsp;
    Unified Mentor Internship &nbsp;·&nbsp; Rishi Prajapati &nbsp;·&nbsp; 2026
</div>
""", unsafe_allow_html=True)
