"""
app/pages/2_📈_Promotion_Gap_Monitor.py
────────────────────────────────────────────────────────────────────────────────
Promotion Stagnation Monitor — Drill-down across departments, job levels & roles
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

from src.utils import (
    GAP_PALETTE,
    PAN_NAVY,
    PAN_ORANGE,
    alert,
    divider,
    download_csv,
    empty_state_guard,
    fmt_fig,
    hero,
    load_data,
    render_sidebar,
    safe_mean,
    safe_pct,
    section,
    setup_page,
)

setup_page("Promotion Gap Monitor | PAN HR Analytics")

df = load_data()
fdf = render_sidebar(df)
empty_state_guard(fdf)

# ── Hero ───────────────────────────────────────────────────────────────────────
hero(
    "Promotion Gap Monitor",
    "Track promotion stagnation patterns across departments, job levels, job roles, and career clusters. "
    "Identify systemic bottlenecks in the internal career mobility pipeline.",
    badges=[
        "Promotion Gap Ratio",
        "Role Stagnation Index",
        "Gap Scoring: High / Medium / Low",
        "ML Risk Integrated",
    ],
    icon_name="promotion",
)

# ── KPIs ───────────────────────────────────────────────────────────────────────
high = int((fdf["promotion_gap_score"] == "High").sum())
med = int((fdf["promotion_gap_score"] == "Medium").sum())
low = int((fdf["promotion_gap_score"] == "Low").sum())
avg_since = safe_mean(fdf["YearsSinceLastPromotion"])
avg_ratio = safe_mean(fdf["promotion_gap_ratio"])
avg_stag = safe_mean(fdf["role_stagnation_index"])

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("High-Risk Employees", f"{high:,}", f"{safe_pct(high, len(fdf)):.1f}% of cohort")
c2.metric("Medium-Risk Employees", f"{med:,}", f"{safe_pct(med, len(fdf)):.1f}% of cohort")
c3.metric("Low-Risk Employees", f"{low:,}", f"{safe_pct(low, len(fdf)):.1f}% of cohort")
c4.metric("Avg Yrs Since Promo", f"{avg_since:.2f}")
c5.metric("Avg Promo Gap Ratio", f"{avg_ratio:.3f}")
c6.metric("Avg Stagnation Index", f"{avg_stag:.3f}")

divider()

# ── Stacked bar: dept × gap score ──────────────────────────────────────────────
section("Promotion Gap Distribution Across Departments & Roles", icon_name="dept")

col1, col2 = st.columns(2)

with col1:
    dept_gap = fdf.groupby(["Department", "promotion_gap_score"]).size().reset_index(name="Count")
    fig1 = px.bar(
        dept_gap,
        x="Department",
        y="Count",
        color="promotion_gap_score",
        color_discrete_map=GAP_PALETTE,
        category_orders={"promotion_gap_score": ["High", "Medium", "Low"]},
        barmode="stack",
        text="Count",
    )
    fig1.update_traces(
        textposition="inside",
        textfont_size=10,
        marker_line_color="white",
        marker_line_width=1.2,
    )
    fmt_fig(fig1, height=360, title="Gap Score Distribution by Department")
    fig1.update_layout(xaxis_title="", yaxis_title="Employees", legend_title="Risk Level")
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    role_gap = fdf.groupby(["JobRole", "promotion_gap_score"]).size().reset_index(name="Count")
    fig2 = px.bar(
        role_gap,
        x="Count",
        y="JobRole",
        color="promotion_gap_score",
        color_discrete_map=GAP_PALETTE,
        category_orders={"promotion_gap_score": ["High", "Medium", "Low"]},
        barmode="stack",
        orientation="h",
    )
    fig2.update_traces(marker_line_color="white", marker_line_width=1)
    fmt_fig(fig2, height=360, title="Gap Score Distribution by Job Role")
    fig2.update_layout(yaxis_title="", xaxis_title="Employees", legend_title="Risk Level")
    st.plotly_chart(fig2, use_container_width=True)

divider()

# ── Heatmap: dept × job level ──────────────────────────────────────────────────
section("Promotion Gap Heatmap — Department x Job Level", icon_name="risk")

col3, col4 = st.columns(2)

with col3:
    heat_df = fdf.groupby(["Department", "JobLevel"])["promotion_gap_ratio"].mean().reset_index()
    heat_pivot = heat_df.pivot(index="Department", columns="JobLevel", values="promotion_gap_ratio")
    fig3 = go.Figure(
        go.Heatmap(
            z=heat_pivot.values,
            x=[f"Level {c}" for c in heat_pivot.columns],
            y=heat_pivot.index.tolist(),
            colorscale=[[0, "#00A878"], [0.5, "#F4A261"], [1, "#E63946"]],
            text=np.round(heat_pivot.values, 3),
            texttemplate="%{text}",
            textfont_size=11,
            showscale=True,
            colorbar=dict(title="Gap Ratio", tickfont_size=9),
        )
    )
    fmt_fig(fig3, height=310, title="Avg Promotion Gap Ratio — Dept x Job Level")
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    heat_stag = fdf.groupby(["Department", "JobLevel"])["role_stagnation_index"].mean().reset_index()
    stag_pivot = heat_stag.pivot(index="Department", columns="JobLevel", values="role_stagnation_index")
    fig4 = go.Figure(
        go.Heatmap(
            z=stag_pivot.values,
            x=[f"Level {c}" for c in stag_pivot.columns],
            y=stag_pivot.index.tolist(),
            colorscale=[[0, "#00A878"], [0.5, "#F4A261"], [1, "#E63946"]],
            text=np.round(stag_pivot.values, 3),
            texttemplate="%{text}",
            textfont_size=11,
            showscale=True,
            colorbar=dict(title="Stagnation Idx", tickfont_size=9),
        )
    )
    fmt_fig(fig4, height=310, title="Avg Role Stagnation Index — Dept x Job Level")
    st.plotly_chart(fig4, use_container_width=True)

divider()

# ── Distribution plots ─────────────────────────────────────────────────────────
section("Gap & Stagnation Score Distributions", icon_name="pulse")

col5, col6 = st.columns(2)

with col5:
    fig5 = go.Figure()
    for gap, color in GAP_PALETTE.items():
        sub = fdf[fdf["promotion_gap_score"] == gap]["promotion_gap_ratio"]
        if len(sub) > 0:
            fig5.add_trace(
                go.Histogram(
                    x=sub,
                    name=gap,
                    marker_color=color,
                    opacity=0.72,
                    nbinsx=25,
                    marker_line_color="white",
                    marker_line_width=0.8,
                )
            )
    fig5.update_layout(
        barmode="overlay",
        xaxis_title="Promotion Gap Ratio",
        yaxis_title="Count",
        legend_title="Risk Level",
    )
    fmt_fig(fig5, height=330, title="Promotion Gap Ratio Distribution by Risk Level")
    st.plotly_chart(fig5, use_container_width=True)

with col6:
    fig6 = px.violin(
        fdf,
        x="promotion_gap_score",
        y="role_stagnation_index",
        color="promotion_gap_score",
        color_discrete_map=GAP_PALETTE,
        box=True,
        points="outliers",
        category_orders={"promotion_gap_score": ["High", "Medium", "Low"]},
    )
    fig6.update_layout(
        xaxis_title="Promotion Gap Score",
        yaxis_title="Role Stagnation Index",
        showlegend=False,
    )
    fmt_fig(fig6, height=330, title="Role Stagnation Index by Risk Level (Violin)")
    st.plotly_chart(fig6, use_container_width=True)

divider()

# ── Scatter: Years in role vs. Promo gap ───────────────────────────────────────
section("Stagnation Deep Dive — Time-in-Role vs. Promotion Gap", icon_name="overtime")

fig7 = px.scatter(
    fdf,
    x="YearsInCurrentRole",
    y="YearsSinceLastPromotion",
    color="promotion_gap_score",
    color_discrete_map=GAP_PALETTE,
    size="MonthlyIncome",
    size_max=18,
    symbol="Attrition",
    symbol_map={"Yes": "x", "No": "circle"},
    opacity=0.72,
    hover_data=["Department", "JobRole", "cluster_label", "YearsAtCompany"],
    category_orders={"promotion_gap_score": ["High", "Medium", "Low"]},
)
fig7.update_traces(marker_line_width=0.5, marker_line_color="white")
fig7.update_layout(
    xaxis_title="Years in Current Role",
    yaxis_title="Years Since Last Promotion",
    legend_title="Risk Level",
)
fmt_fig(fig7, height=440, title="Years in Role vs. Years Since Promotion (size = income · x = resigned)")
st.plotly_chart(fig7, use_container_width=True)

divider()

# ── Avg promotion gap by job role — sorted ─────────────────────────────────────
section("Worst-Affected Job Roles", icon_name="target")

role_avg = (
    fdf.groupby("JobRole")
    .agg(
        Avg_Gap_Ratio=("promotion_gap_ratio", "mean"),
        Avg_Stagnation=("role_stagnation_index", "mean"),
        High_Risk_Count=("promotion_gap_score", lambda x: (x == "High").sum()),
        Employees=("JobRole", "count"),
        Attrition_Rate=("Attrition_num", lambda x: x.mean() * 100),
    )
    .round(3)
    .reset_index()
    .sort_values("Avg_Gap_Ratio", ascending=False)
)

fig8 = go.Figure()
fig8.add_trace(
    go.Bar(
        y=role_avg["JobRole"],
        x=role_avg["Avg_Gap_Ratio"],
        orientation="h",
        name="Avg Promotion Gap Ratio",
        marker_color=PAN_ORANGE,
        marker_line_color="white",
        text=role_avg["Avg_Gap_Ratio"].map("{:.3f}".format),
        textposition="outside",
    )
)
fig8.add_trace(
    go.Scatter(
        y=role_avg["JobRole"],
        x=role_avg["Avg_Stagnation"],
        mode="markers",
        name="Avg Stagnation Index",
        marker=dict(color=PAN_NAVY, size=11, symbol="diamond"),
    )
)
fig8.update_layout(
    xaxis_title="Score (0–1)",
    yaxis_title="",
    xaxis_range=[0, max(0.3, role_avg[["Avg_Gap_Ratio", "Avg_Stagnation"]].max().max() * 1.18)],
    legend=dict(x=0.68, y=0.05),
    yaxis_autorange="reversed",
)
fmt_fig(fig8, height=420, title="Promotion Gap Ratio & Stagnation Index by Job Role")
st.plotly_chart(fig8, use_container_width=True)

divider()

# ── High-risk employee table ───────────────────────────────────────────────────
section("High-Risk Employee Register — Promotion Stagnation", icon_name="risk")

high_df = fdf[fdf["promotion_gap_score"] == "High"].copy()
if len(high_df) > 0:
    cols_show = [
        "EmployeeNumber",
        "Department",
        "JobRole",
        "JobLevel",
        "YearsAtCompany",
        "YearsSinceLastPromotion",
        "promotion_gap_ratio",
        "role_stagnation_index",
        "cluster_label",
        "Attrition",
        "MonthlyIncome",
    ]
    if "attrition_risk_score" in high_df.columns:
        cols_show.append("attrition_risk_score")
    cols_show = [c for c in cols_show if c in high_df.columns]

    fmt_tbl = {
        "promotion_gap_ratio": "{:.3f}",
        "role_stagnation_index": "{:.3f}",
        "MonthlyIncome": "${:,.0f}",
    }
    grad_cols = ["promotion_gap_ratio", "role_stagnation_index"]
    if "attrition_risk_score" in cols_show:
        fmt_tbl["attrition_risk_score"] = "{:.1%}"
        grad_cols.append("attrition_risk_score")

    st.dataframe(
        high_df[cols_show]
        .sort_values("promotion_gap_ratio", ascending=False)
        .reset_index(drop=True)
        .style.background_gradient(subset=grad_cols, cmap="Reds")
        .format(fmt_tbl),
        use_container_width=True,
        height=420,
    )
    st.caption(f"Displaying {len(high_df):,} high-risk employees (sorted by promotion gap ratio)")

    cdl, _ = st.columns([1.5, 5])
    with cdl:
        download_csv(high_df[cols_show], "high_risk_employees.csv", "Export High-Risk List")
else:
    st.info("No High-Risk promotion gap employees exist in the current filter slice.")

divider()

# ── Insights ───────────────────────────────────────────────────────────────────
section("Key Findings", icon_name="spark")

_dept_grp = fdf.groupby("Department")["promotion_gap_ratio"].mean()
top_dept = _dept_grp.idxmax() if len(_dept_grp) > 0 else "N/A"

_role_grp = fdf.groupby("JobRole")["promotion_gap_ratio"].mean()
top_role = _role_grp.idxmax() if len(_role_grp) > 0 else "N/A"

ia, ib, ic = st.columns(3)
with ia:
    alert(
        "critical",
        f"""
        <b>Highest-Gap Department: {top_dept}</b><br>
        Employees in <b>{top_dept}</b> exhibit the highest average promotion gap ratio,
        signalling structural bottlenecks in career progression that require HR review.
        """,
    )
with ib:
    alert(
        "warning",
        f"""
        <b>Most Stagnant Job Role: {top_role}</b><br>
        <b>{top_role}</b> employees show disproportionately high time-in-role relative to tenure.
        A structured promotion review cycle is recommended for this role.
        """,
    )
with ic:
    alert(
        "success",
        f"""
        <b>Action Recommendation</b><br>
        The <b>{len(high_df):,}</b> high-risk employees identified above should be prioritized for
        Individual Development Plans (IDPs) with 6-month promotion milestone reviews.
        """,
    )
