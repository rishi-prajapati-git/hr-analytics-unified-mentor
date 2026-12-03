"""
app/pages/4_👔_Managerial_Insights.py
────────────────────────────────────────────────────────────────────────────────
Managerial & Organisational Insight Dashboard
Palo Alto Networks  |  Unified Mentor Internship  |  2026
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.utils import (
    CLUSTER_COLORS,
    GAP_PALETTE,
    PAN_NAVY,
    PAN_ORANGE,
    divider,
    download_csv,
    empty_state_guard,
    fmt_fig,
    hero,
    insight,
    load_data,
    render_sidebar,
    safe_mean,
    safe_pct,
    section,
    setup_page,
)

setup_page("Managerial Insights | PAN HR Analytics")

df = load_data()
fdf = render_sidebar(df)
empty_state_guard(fdf)

# ── Hero ───────────────────────────────────────────────────────────────────────
hero(
    "Managerial & Organisational Insights",
    "Examine manager continuity, compensation equity, overtime burnout, satisfaction drivers, "
    "and cross-feature correlations to uncover systemic organisational levers.",
    badges=[
        "Manager Stability",
        "Income Equity",
        "Overtime Impact",
        "Correlation Analysis",
        "Satisfaction Drivers",
    ],
    icon_name="managerial",
)

# ── KPIs ───────────────────────────────────────────────────────────────────────
avg_mgr = safe_mean(fdf["manager_stability"])
avg_inc = safe_mean(fdf["MonthlyIncome"])
avg_ot = safe_pct((fdf["OverTime"] == "Yes").sum(), len(fdf)) if "OverTime" in fdf.columns else 0.0
avg_wlb = safe_mean(fdf["WorkLifeBalance"]) if "WorkLifeBalance" in fdf.columns else 0.0
avg_env = safe_mean(fdf["EnvironmentSatisfaction"]) if "EnvironmentSatisfaction" in fdf.columns else 0.0
avg_rel = safe_mean(fdf["RelationshipSatisfaction"]) if "RelationshipSatisfaction" in fdf.columns else 0.0

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Avg Mgr Stability", f"{avg_mgr:.3f}")
c2.metric("Avg Monthly Income", f"${avg_inc:,.0f}")
c3.metric("Overtime Rate", f"{avg_ot:.1f}%")
c4.metric("Avg Work-Life Balance", f"{avg_wlb:.2f} / 4")
c5.metric("Environment Sat.", f"{avg_env:.2f} / 4")
c6.metric("Relationship Sat.", f"{avg_rel:.2f} / 4")

divider()

# ── Manager stability ──────────────────────────────────────────────────────────
section("Manager Stability Analysis", icon_name="managerial")

col1, col2 = st.columns(2)

with col1:
    ms_cluster = (
        fdf.groupby("cluster_label")["manager_stability"]
        .mean()
        .reset_index()
        .sort_values("manager_stability")
    )
    ms_cluster["color"] = ms_cluster["cluster_label"].map(CLUSTER_COLORS)
    fig1 = go.Figure(
        go.Bar(
            y=ms_cluster["cluster_label"],
            x=ms_cluster["manager_stability"],
            orientation="h",
            marker_color=ms_cluster["color"],
            marker_line_color="white",
            text=ms_cluster["manager_stability"].map("{:.3f}".format),
            textposition="outside",
        )
    )
    fig1.update_layout(
        xaxis_title="Manager Stability Score (0–1)",
        yaxis_title="",
        xaxis_range=[0, max(0.2, ms_cluster["manager_stability"].max() * 1.25)],
    )
    fmt_fig(fig1, height=320, title="Manager Stability by Career Cluster")
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    ms_dept = (
        fdf.groupby("Department")["manager_stability"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    ms_dept.columns = ["Department", "Mean", "Std"]
    ms_dept["Std"] = ms_dept["Std"].fillna(0.0)
    fig2 = go.Figure()
    fig2.add_trace(
        go.Bar(
            x=ms_dept["Department"],
            y=ms_dept["Mean"],
            marker_color=PAN_NAVY,
            marker_line_color="white",
            name="Avg Stability",
            error_y=dict(
                type="data",
                array=ms_dept["Std"],
                visible=True,
                color="#a0aec0",
                thickness=1.5,
                width=6,
            ),
            text=ms_dept["Mean"].map("{:.3f}".format),
            textposition="outside",
        )
    )
    fig2.update_layout(
        xaxis_title="",
        yaxis_title="Manager Stability Score",
        yaxis_range=[0, 1.15],
        showlegend=False,
    )
    fmt_fig(fig2, height=320, title="Manager Stability by Department (+/- 1 Std Dev)")
    st.plotly_chart(fig2, use_container_width=True)

fig_ms = px.scatter(
    fdf,
    x="manager_stability",
    y="JobSatisfaction",
    color="Attrition",
    color_discrete_map={"Yes": "#E63946", "No": "#00A878"},
    size="YearsAtCompany",
    size_max=16,
    opacity=0.65,
    hover_data=["Department", "JobRole", "cluster_label"],
)
fig_ms.update_layout(xaxis_title="Manager Stability (0–1)", yaxis_title="Job Satisfaction (1–4)")
fmt_fig(fig_ms, height=380, title="Manager Stability vs. Job Satisfaction — Colored by Attrition")
st.plotly_chart(fig_ms, use_container_width=True)

divider()

# ── Income equity ──────────────────────────────────────────────────────────────
section("Compensation & Income Equity Analysis", icon_name="level")

col3, col4 = st.columns(2)

with col3:
    fig3 = px.box(
        fdf,
        x="JobLevel",
        y="MonthlyIncome",
        color="Attrition",
        color_discrete_map={"Yes": "#E63946", "No": "#00A878"},
        notched=True,
        points="outliers",
    )
    fig3.update_layout(xaxis_title="Job Level", yaxis_title="Monthly Income ($)")
    fmt_fig(fig3, height=360, title="Income Distribution by Job Level & Attrition Status")
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    inc_dept = fdf.groupby(["Department", "promotion_gap_score"])["MonthlyIncome"].mean().reset_index()
    inc_dept.columns = ["Department", "Gap Score", "Avg Income"]
    fig4 = px.bar(
        inc_dept,
        x="Department",
        y="Avg Income",
        color="Gap Score",
        color_discrete_map=GAP_PALETTE,
        barmode="group",
        text=inc_dept["Avg Income"].map("${:,.0f}".format),
    )
    fig4.update_traces(
        textposition="outside",
        textfont_size=9,
        marker_line_color="white",
        marker_line_width=1.2,
    )
    fig4.update_layout(
        xaxis_title="",
        yaxis_title="Avg Monthly Income ($)",
        yaxis_range=[0, max(1000, inc_dept["Avg Income"].max() * 1.2)],
        legend_title="Gap Risk",
    )
    fmt_fig(fig4, height=360, title="Average Income by Department & Promotion Gap Score")
    st.plotly_chart(fig4, use_container_width=True)

if len(fdf) >= 10 and fdf["YearsAtCompany"].nunique() > 1:
    try:
        fig_ir = px.scatter(
            fdf,
            x="YearsAtCompany",
            y="MonthlyIncome",
            color="cluster_label",
            color_discrete_map=CLUSTER_COLORS,
            opacity=0.55,
            size_max=10,
            trendline="ols",
            trendline_scope="overall",
            trendline_color_override=PAN_NAVY,
        )
    except Exception:
        fig_ir = px.scatter(
            fdf,
            x="YearsAtCompany",
            y="MonthlyIncome",
            color="cluster_label",
            color_discrete_map=CLUSTER_COLORS,
            opacity=0.55,
            size_max=10,
        )
else:
    fig_ir = px.scatter(
        fdf,
        x="YearsAtCompany",
        y="MonthlyIncome",
        color="cluster_label",
        color_discrete_map=CLUSTER_COLORS,
        opacity=0.55,
        size_max=10,
    )
fig_ir.update_layout(xaxis_title="Years at Company", yaxis_title="Monthly Income ($)")
fmt_fig(fig_ir, height=380, title="Income vs. Tenure — OLS Trend by Career Cluster")
st.plotly_chart(fig_ir, use_container_width=True)

divider()

# ── Overtime & Work-Life Balance ───────────────────────────────────────────────
section("Overtime, Work-Life Balance & Attrition Impact", icon_name="overtime")

col5, col6 = st.columns(2)

with col5:
    if "OverTime" in fdf.columns:
        ot_att = (
            fdf.groupby("OverTime")["Attrition"].apply(lambda x: (x == "Yes").mean() * 100).reset_index()
        )
        ot_att.columns = ["OverTime", "Attrition Rate (%)"]
        ot_att["color"] = ot_att["OverTime"].map({"Yes": "#E63946", "No": "#00A878"})
        fig5 = go.Figure(
            go.Bar(
                x=ot_att["OverTime"],
                y=ot_att["Attrition Rate (%)"],
                marker_color=ot_att["color"],
                marker_line_color="white",
                width=0.4,
                text=ot_att["Attrition Rate (%)"].map("{:.1f}%".format),
                textposition="outside",
            )
        )
        fig5.update_layout(
            xaxis_title="Overtime Status",
            yaxis_title="Attrition Rate (%)",
            yaxis_range=[0, max(5.0, ot_att["Attrition Rate (%)"].max() * 1.3)],
        )
        fmt_fig(fig5, height=320, title="Attrition Rate: Overtime vs. Non-Overtime Employees")
        st.plotly_chart(fig5, use_container_width=True)

with col6:
    if "WorkLifeBalance" in fdf.columns:
        wlb_att = (
            fdf.groupby("WorkLifeBalance")["Attrition"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .reset_index()
        )
        wlb_att.columns = ["WLB Score", "Attrition Rate (%)"]
        fig6 = px.line(
            wlb_att,
            x="WLB Score",
            y="Attrition Rate (%)",
            markers=True,
            color_discrete_sequence=[PAN_ORANGE],
        )
        fig6.update_traces(line_width=2.5, marker_size=10)
        fig6.update_layout(
            xaxis_title="Work-Life Balance Score (1=Bad, 4=Best)",
            yaxis_title="Attrition Rate (%)",
            xaxis=dict(
                tickvals=[1, 2, 3, 4],
                ticktext=["1 — Bad", "2 — Good", "3 — Better", "4 — Best"],
            ),
        )
        fmt_fig(fig6, height=320, title="Work-Life Balance Score vs. Attrition Rate")
        st.plotly_chart(fig6, use_container_width=True)

if "OverTime" in fdf.columns and "WorkLifeBalance" in fdf.columns:
    ot_wlb = (
        fdf.groupby(["OverTime", "WorkLifeBalance"])["Attrition"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index()
    )
    ot_wlb.columns = ["OverTime", "WLB Score", "Attrition Rate (%)"]
    fig_ow = px.line(
        ot_wlb,
        x="WLB Score",
        y="Attrition Rate (%)",
        color="OverTime",
        color_discrete_map={"Yes": "#E63946", "No": "#00A878"},
        markers=True,
    )
    fig_ow.update_traces(line_width=2.5, marker_size=10)
    fig_ow.update_layout(
        xaxis_title="Work-Life Balance Score (1–4)",
        yaxis_title="Attrition Rate (%)",
        legend_title="Overtime",
    )
    fmt_fig(fig_ow, height=340, title="Attrition Rate by WLB Score — Split by Overtime Status")
    st.plotly_chart(fig_ow, use_container_width=True)

divider()

# ── Satisfaction dimensions ────────────────────────────────────────────────────
section("Multi-Dimensional Satisfaction Analysis", icon_name="pulse")

sat_cols = [
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
    "WorkLifeBalance",
]
sat_cols = [c for c in sat_cols if c in fdf.columns]

if len(sat_cols) >= 2:
    sat_dept = fdf.groupby("Department")[sat_cols].mean().round(2).reset_index()
    fig_sat = go.Figure()
    for col in sat_cols:
        fig_sat.add_trace(
            go.Bar(
                x=sat_dept["Department"],
                y=sat_dept[col],
                name=col.replace("Satisfaction", "Sat.").replace("WorkLifeBalance", "WLB"),
                marker_line_color="white",
                marker_line_width=1,
            )
        )
    fig_sat.update_layout(
        barmode="group",
        xaxis_title="",
        yaxis_title="Avg Score (1–4)",
        yaxis_range=[0, 4.5],
        legend_title="Satisfaction Dimension",
    )
    fmt_fig(fig_sat, height=360, title="Average Satisfaction Scores by Department")
    st.plotly_chart(fig_sat, use_container_width=True)

divider()

# ── Correlation heatmap ────────────────────────────────────────────────────────
section("Feature Correlation Matrix", icon_name="ml")

corr_cols = [
    "promotion_gap_ratio",
    "role_stagnation_index",
    "training_intensity_score",
    "manager_stability",
    "JobSatisfaction",
    "MonthlyIncome",
    "YearsAtCompany",
    "YearsSinceLastPromotion",
    "Attrition_num",
    "PerformanceRating",
]
if "WorkLifeBalance" in fdf.columns:
    corr_cols.append("WorkLifeBalance")
if "EnvironmentSatisfaction" in fdf.columns:
    corr_cols.append("EnvironmentSatisfaction")
corr_cols = [c for c in corr_cols if c in fdf.columns]

corr = fdf[corr_cols].corr().fillna(0).round(3)
labels = [c.replace("_", " ").replace("Satisfaction", "Sat.") for c in corr.columns]
fig_c = go.Figure(
    go.Heatmap(
        z=corr.values,
        x=labels,
        y=labels,
        colorscale=[[0, "#E63946"], [0.5, "white"], [1, "#00A878"]],
        zmid=0,
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont_size=9,
        showscale=True,
        colorbar=dict(title="r", tickfont_size=9, len=0.8),
    )
)
fmt_fig(fig_c, height=550, title="Feature Correlation Matrix — Pearson r")
fig_c.update_layout(
    margin=dict(l=120, r=20, t=60, b=120),
    xaxis_tickangle=-40,
    yaxis_autorange="reversed",
)
st.plotly_chart(fig_c, use_container_width=True)

divider()

# ── Department Scorecard ───────────────────────────────────────────────────────
section("Department Performance Scorecard", icon_name="dept")

agg_cols = {
    "Employees": ("Department", "count"),
    "Attrition Rate (%)": ("Attrition_num", lambda x: round(x.mean() * 100, 1)),
    "Avg Promo Gap": ("promotion_gap_ratio", "mean"),
    "Avg Stagnation": ("role_stagnation_index", "mean"),
    "Avg Mgr Stability": ("manager_stability", "mean"),
    "Avg Income ($)": ("MonthlyIncome", "mean"),
    "Avg Satisfaction": ("JobSatisfaction", "mean"),
    "Retention Opps": ("retention_opportunity", "sum"),
}
if "WorkLifeBalance" in fdf.columns:
    agg_cols["Avg WLB"] = ("WorkLifeBalance", "mean")
if "attrition_risk_score" in fdf.columns:
    agg_cols["Avg ML Risk (%)"] = ("attrition_risk_score", lambda x: round(x.mean() * 100, 1))

scorecard = fdf.groupby("Department").agg(**agg_cols).round(2).reset_index()
fmt_sc = {
    "Attrition Rate (%)": "{:.1f}%",
    "Avg Promo Gap": "{:.3f}",
    "Avg Stagnation": "{:.3f}",
    "Avg Mgr Stability": "{:.3f}",
    "Avg Income ($)": "${:,.0f}",
    "Avg Satisfaction": "{:.2f}",
}
if "Avg ML Risk (%)" in scorecard.columns:
    fmt_sc["Avg ML Risk (%)"] = "{:.1f}%"

st.dataframe(
    scorecard.style.background_gradient(
        subset=["Attrition Rate (%)", "Avg Promo Gap", "Avg Stagnation"], cmap="RdYlGn_r"
    )
    .background_gradient(subset=["Avg Mgr Stability", "Avg Satisfaction"], cmap="RdYlGn")
    .format(fmt_sc),
    use_container_width=True,
)

cdl, _ = st.columns([1.5, 4])
with cdl:
    download_csv(scorecard, "department_scorecard.csv", "Export Scorecard")

divider()

# ── Insights ───────────────────────────────────────────────────────────────────
section("Organisational Recommendations", icon_name="spark")

ia, ib, ic = st.columns(3)
with ia:
    insight(
        "Manager Continuity as a Retention Lever",
        "Manager stability correlates directly with career sponsorship and role satisfaction. "
        "Protecting manager continuity for high-tenure cohorts lowers disruption and stagnation risk.",
        icon_name="managerial",
    )
with ib:
    overtime_att = safe_mean(fdf[fdf["OverTime"] == "Yes"]["Attrition_num"]) * 100 if "OverTime" in fdf.columns else 0.0
    insight(
        f"Overtime Multiplies Attrition Risk ({overtime_att:.1f}% attrition)",
        "Employees logging regular overtime experience dramatically higher turnover, especially when "
        "paired with low work-life balance scores. Workload rebalancing yields immediate retention gains.",
        icon_name="overtime",
    )
with ic:
    insight(
        "Income Equity by Career Stage",
        "Pay disparities between high-gap and low-gap employees within the same job level signal "
        "compensation compression that compounds promotion frustration.",
        icon_name="level",
    )
