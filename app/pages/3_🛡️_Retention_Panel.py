"""
app/pages/3_🛡️_Retention_Panel.py
────────────────────────────────────────────────────────────────────────────────
Retention Opportunity Panel — Actionable employee retention intelligence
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

setup_page("Retention Panel | PAN HR Analytics")

df = load_data()
fdf = render_sidebar(df)
empty_state_guard(fdf)

# ── Hero ───────────────────────────────────────────────────────────────────────
hero(
    "Retention Opportunity Panel",
    "Proactively identify employees who are currently retained yet structurally at risk — "
    "the highest-value cohort for targeted career interventions before disengagement occurs.",
    badges=[
        "Engaged but Stagnant",
        "Pre-Attrition Detection",
        "IDP Priority Queue",
        "Training Gap Analysis",
    ],
    icon_name="retention",
)

# ── KPIs ───────────────────────────────────────────────────────────────────────
total = len(fdf)
retained = int((fdf["Attrition"] == "No").sum())
churned = int((fdf["Attrition"] == "Yes").sum())
ret_opp = int(fdf["retention_opportunity"].sum()) if "retention_opportunity" in fdf.columns else 0
train_nd = int(fdf["training_need"].sum()) if "training_need" in fdf.columns else 0
avg_sat = safe_mean(fdf["JobSatisfaction"])
avg_env = safe_mean(fdf["EnvironmentSatisfaction"]) if "EnvironmentSatisfaction" in fdf.columns else 0.0

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Currently Retained", f"{retained:,}")
c2.metric("Already Churned", f"{churned:,}", f"{safe_pct(churned, total):.1f}% attrition rate")
c3.metric("Retention Opps", f"{ret_opp:,}", "Act now to prevent churn")
c4.metric("Need Upskilling", f"{train_nd:,}")
c5.metric("Avg Job Satisfaction", f"{avg_sat:.2f} / 4")
c6.metric("Avg Environment Sat.", f"{avg_env:.2f} / 4")

divider()

# ── Funnel chart ───────────────────────────────────────────────────────────────
section("Retention Risk Funnel", icon_name="retention")

col_f, col_pie = st.columns([1.4, 1])

with col_f:
    funnel_df = pd.DataFrame(
        {
            "Stage": [
                "Total Workforce",
                "Currently Retained",
                "Retained + Satisfied (Sat >= 2)",
                "Retained + High Gap Score",
                "Actionable Retention Opportunities",
            ],
            "Count": [
                total,
                retained,
                int(fdf[(fdf["Attrition"] == "No") & (fdf["JobSatisfaction"] >= 2)].shape[0]),
                int(fdf[(fdf["Attrition"] == "No") & (fdf["promotion_gap_score"] == "High")].shape[0]),
                ret_opp,
            ],
        }
    )
    fig_f = go.Figure(
        go.Funnel(
            y=funnel_df["Stage"],
            x=funnel_df["Count"],
            textinfo="value+percent initial",
            textposition="inside",
            marker_color=[PAN_NAVY, "#457B9D", "#F4A261", "#E63946", PAN_ORANGE],
            connector=dict(line=dict(color="white", width=1)),
        )
    )
    fmt_fig(fig_f, height=360, title="Retention Opportunity Funnel — Workforce Drill-Down")
    st.plotly_chart(fig_f, use_container_width=True)

with col_pie:
    if "training_need" in fdf.columns:
        tr_cnt = fdf["training_need"].value_counts().reset_index()
        tr_cnt.columns = ["Need Training", "Count"]
        tr_cnt["Label"] = tr_cnt["Need Training"].map({1: "Needs Training", 0: "Adequate Training"})
        fig_pie = px.pie(
            tr_cnt,
            names="Label",
            values="Count",
            hole=0.55,
            color="Label",
            color_discrete_map={"Needs Training": PAN_ORANGE, "Adequate Training": "#00A878"},
        )
        fig_pie.update_traces(
            textposition="outside",
            textinfo="percent+label",
            marker=dict(line=dict(color="white", width=2)),
        )
        fig_pie.add_annotation(
            text=f"<b>{train_nd:,}</b><br>need<br>training",
            x=0.5,
            y=0.5,
            font_size=13,
            showarrow=False,
        )
        fmt_fig(fig_pie, height=360, title="Training Needs Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)

divider()

# ── Retention opps breakdown ───────────────────────────────────────────────────
section("Retention Opportunity Breakdown", icon_name="dept")

ret_df = (
    fdf[fdf["retention_opportunity"] == 1].copy()
    if "retention_opportunity" in fdf.columns
    else pd.DataFrame()
)

if len(ret_df) > 0:
    col_a, col_b = st.columns(2)

    with col_a:
        dept_ret = (
            ret_df.groupby("Department").size().reset_index(name="Count").sort_values("Count", ascending=False)
        )
        fig_d = go.Figure(
            go.Bar(
                x=dept_ret["Department"],
                y=dept_ret["Count"],
                marker_color=PAN_NAVY,
                marker_line_color="white",
                text=dept_ret["Count"],
                textposition="outside",
            )
        )
        fig_d.update_layout(
            xaxis_title="",
            yaxis_title="Employees",
            yaxis_range=[0, max(5, dept_ret["Count"].max() * 1.22)],
        )
        fmt_fig(fig_d, height=310, title="Retention Opportunities by Department")
        st.plotly_chart(fig_d, use_container_width=True)

    with col_b:
        role_ret = ret_df.groupby("JobRole").size().reset_index(name="Count").sort_values("Count")
        fig_r = go.Figure(
            go.Bar(
                y=role_ret["JobRole"],
                x=role_ret["Count"],
                orientation="h",
                marker_color=PAN_ORANGE,
                marker_line_color="white",
                text=role_ret["Count"],
                textposition="outside",
            )
        )
        fig_r.update_layout(
            yaxis_title="",
            xaxis_title="Employees",
            xaxis_range=[0, max(5, role_ret["Count"].max() * 1.18)],
        )
        fmt_fig(fig_r, height=310, title="Retention Opportunities by Job Role")
        st.plotly_chart(fig_r, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        fig_s = px.scatter(
            ret_df,
            x="YearsAtCompany",
            y="JobSatisfaction",
            color="promotion_gap_ratio",
            color_continuous_scale=[[0, "#00A878"], [0.5, "#F4A261"], [1, "#E63946"]],
            size="MonthlyIncome",
            size_max=18,
            hover_data=["Department", "JobRole", "cluster_label"],
            opacity=0.75,
        )
        fig_s.update_coloraxes(colorbar_title="Gap Ratio")
        fig_s.update_layout(xaxis_title="Years at Company", yaxis_title="Job Satisfaction (1–4)")
        fmt_fig(fig_s, height=340, title="Retention Opp — Tenure x Satisfaction (color = gap severity)")
        st.plotly_chart(fig_s, use_container_width=True)

    with col_d:
        if "attrition_risk_category" in ret_df.columns:
            ml_ret = ret_df["attrition_risk_category"].value_counts().reset_index()
            ml_ret.columns = ["ML Risk Tier", "Count"]
            fig_g = px.bar(
                ml_ret,
                x="ML Risk Tier",
                y="Count",
                color="ML Risk Tier",
                color_discrete_map={"High Risk": "#E63946", "Medium Risk": "#F4A261", "Low Risk": "#00A878"},
                text="Count",
            )
            fig_g.update_traces(textposition="outside", marker_line_color="white")
            fig_g.update_layout(
                showlegend=False,
                xaxis_title="ML Attrition Risk Tier",
                yaxis_title="Employees",
                yaxis_range=[0, max(5, ml_ret["Count"].max() * 1.25)],
            )
            fmt_fig(fig_g, height=340, title="ML Attrition Risk Within Retention Cohort")
            st.plotly_chart(fig_g, use_container_width=True)
        else:
            gap_ret = ret_df["promotion_gap_score"].value_counts().reset_index()
            gap_ret.columns = ["Score", "Count"]
            fig_g = px.bar(
                gap_ret,
                x="Score",
                y="Count",
                color="Score",
                color_discrete_map=GAP_PALETTE,
                text="Count",
            )
            fig_g.update_traces(textposition="outside", marker_line_color="white")
            fig_g.update_layout(
                showlegend=False,
                xaxis_title="Promotion Risk",
                yaxis_title="Employees",
                yaxis_range=[0, max(5, gap_ret["Count"].max() * 1.25)],
            )
            fmt_fig(fig_g, height=340, title="Gap Score Within Retention Opportunity Cohort")
            st.plotly_chart(fig_g, use_container_width=True)

    divider()

    # ── Cluster distribution of retention opps ─────────────────────────────────
    section("Which Clusters Contain the Most Retention Opportunities?", icon_name="cluster")
    cl_ret = ret_df.groupby("cluster_label").size().reset_index(name="Retention Opps")
    cl_tot = fdf.groupby("cluster_label").size().reset_index(name="Total")
    cl_mrg = cl_ret.merge(cl_tot, on="cluster_label")
    cl_mrg["Retention %"] = (cl_mrg["Retention Opps"] / cl_mrg["Total"] * 100).round(1)
    cl_mrg["color"] = cl_mrg["cluster_label"].map(CLUSTER_COLORS)
    cl_mrg = cl_mrg.sort_values("Retention Opps", ascending=False)

    fig_cl = go.Figure()
    fig_cl.add_trace(
        go.Bar(
            x=cl_mrg["cluster_label"],
            y=cl_mrg["Retention Opps"],
            name="Retention Opportunities",
            marker_color=cl_mrg["color"],
            text=cl_mrg["Retention Opps"],
            textposition="outside",
        )
    )
    fig_cl.add_trace(
        go.Scatter(
            x=cl_mrg["cluster_label"],
            y=cl_mrg["Retention %"],
            name="Retention % of Cluster",
            mode="markers+lines",
            yaxis="y2",
            line=dict(color=PAN_NAVY, dash="dot", width=2),
            marker=dict(color=PAN_NAVY, size=9),
        )
    )
    fig_cl.update_layout(
        yaxis=dict(title="Count", range=[0, max(5, cl_mrg["Retention Opps"].max() * 1.2)]),
        yaxis2=dict(
            title="Retention % of Cluster",
            overlaying="y",
            side="right",
            ticksuffix="%",
            showgrid=False,
        ),
        xaxis_tickangle=-15,
        legend=dict(x=0.72, y=0.98),
    )
    fmt_fig(fig_cl, height=380, title="Retention Opportunities vs. Cluster Size")
    st.plotly_chart(fig_cl, use_container_width=True)

else:
    st.info("No retention opportunities found with the current filter combination.")

divider()

# ── Training needs ─────────────────────────────────────────────────────────────
section("Training & Upskilling Gap Analysis", icon_name="book")

if "training_need" in fdf.columns:
    col_e, col_f = st.columns(2)

    with col_e:
        train_dept = fdf.groupby("Department")["training_need"].agg(["sum", "count"]).reset_index()
        train_dept.columns = ["Department", "Needs Training", "Total"]
        train_dept["Training Need %"] = (train_dept["Needs Training"] / train_dept["Total"] * 100).round(1)

        fig_t = go.Figure()
        fig_t.add_trace(
            go.Bar(
                x=train_dept["Department"],
                y=train_dept["Needs Training"],
                name="Needs Training",
                marker_color="#F4A261",
                text=train_dept["Needs Training"],
                textposition="outside",
            )
        )
        fig_t.update_layout(
            yaxis_title="Employees",
            xaxis_title="",
            yaxis_range=[0, max(5, train_dept["Needs Training"].max() * 1.2)],
            showlegend=False,
        )
        fmt_fig(fig_t, height=300, title="Employees Needing Training by Department")
        st.plotly_chart(fig_t, use_container_width=True)

    with col_f:
        train_role = (
            fdf.groupby("JobRole")["training_need"]
            .sum()
            .reset_index()
            .sort_values("training_need", ascending=False)
            .head(8)
        )
        train_role.columns = ["Job Role", "Needs Training"]
        fig_tr = px.bar(
            train_role,
            x="Needs Training",
            y="Job Role",
            orientation="h",
            color="Needs Training",
            color_continuous_scale=[[0, "#F0FFF4"], [1, "#F4A261"]],
            text="Needs Training",
        )
        fig_tr.update_coloraxes(showscale=False)
        fig_tr.update_traces(textposition="outside")
        fig_tr.update_layout(
            yaxis_title="",
            xaxis_title="Employees Requiring Upskilling",
            xaxis_range=[0, max(5, train_role["Needs Training"].max() * 1.2)],
            yaxis_autorange="reversed",
        )
        fmt_fig(fig_tr, height=300, title="Top Job Roles with Training Gaps")
        st.plotly_chart(fig_tr, use_container_width=True)

divider()

# ── Priority Action Matrix ─────────────────────────────────────────────────────
section("Retention Action Priority Matrix", icon_name="target")

retained_df = fdf[fdf["Attrition"] == "No"].copy()

if len(retained_df) > 0:
    with st.expander("Customize Action Priority Score Weights", expanded=False):
        w1, w2, w3, w4 = st.columns(4)
        w_gap = w1.slider("Promo Gap Weight", 0.0, 1.0, 0.40, 0.05)
        w_stag = w2.slider("Stagnation Weight", 0.0, 1.0, 0.30, 0.05)
        w_sat = w3.slider("Inverse Satisfaction Weight", 0.0, 1.0, 0.20, 0.05)
        w_mgr = w4.slider("Inverse Mgr Stability Weight", 0.0, 1.0, 0.10, 0.05)

    retained_df["action_score"] = (
        retained_df["promotion_gap_ratio"] * w_gap
        + retained_df["role_stagnation_index"] * w_stag
        + (4 - retained_df["JobSatisfaction"]) / 4.0 * w_sat
        + (1 - retained_df["manager_stability"]) * w_mgr
    ).round(4)

    cols_pick = [
        "EmployeeNumber",
        "Department",
        "JobRole",
        "JobLevel",
        "YearsAtCompany",
        "YearsSinceLastPromotion",
        "promotion_gap_ratio",
        "JobSatisfaction",
        "cluster_label",
        "action_score",
    ]
    if "attrition_risk_score" in retained_df.columns:
        cols_pick.append("attrition_risk_score")

    top_actions = retained_df.nlargest(20, "action_score")[cols_pick].reset_index(drop=True)
    top_actions.index += 1

    rename_cols = [
        "Emp #",
        "Department",
        "Job Role",
        "Level",
        "Tenure (yrs)",
        "Yrs Since Promo",
        "Gap Ratio",
        "Satisfaction",
        "Cluster",
        "Action Priority Score",
    ]
    fmt_act = {"Gap Ratio": "{:.3f}", "Action Priority Score": "{:.4f}", "Satisfaction": "{:.0f}"}
    grad_act = ["Action Priority Score", "Gap Ratio"]
    if "attrition_risk_score" in cols_pick:
        rename_cols.append("ML Risk Prob")
        fmt_act["ML Risk Prob"] = "{:.1%}"
        grad_act.append("ML Risk Prob")

    top_actions.columns = rename_cols

    insight(
        "How the Action Priority Score is Calculated",
        f"<b>Action Priority Score = {w_gap:.2f} x Promo Gap + {w_stag:.2f} x Stagnation "
        f"+ {w_sat:.2f} x Inverse Satisfaction + {w_mgr:.2f} x Inverse Mgr Stability</b><br>"
        "Higher scores highlight retained employees experiencing peak structural stagnation — the immediate IDP queue.",
        icon_name="ml",
    )

    st.dataframe(
        top_actions.style.background_gradient(subset=grad_act, cmap="YlOrRd").format(fmt_act),
        use_container_width=True,
        height=480,
    )

    cdl, _ = st.columns([1.6, 4])
    with cdl:
        download_csv(top_actions.reset_index(), "retention_action_priority.csv", "Export Priority Queue")
else:
    st.info("No retained employees in the current filter slice to rank for the Action Priority Matrix.")

divider()

# ── Insights ───────────────────────────────────────────────────────────────────
section("Strategic Retention Recommendations", icon_name="spark")

ia, ib, ic = st.columns(3)
with ia:
    insight(
        "Fast-Track Promotions",
        f"{ret_opp:,} employees are satisfied and retained yet career-stagnant. "
        "An accelerated promotion review cycle targeting these individuals converts "
        "latent attrition risk into long-term high retention.",
        icon_name="promotion",
    )
with ib:
    insight(
        "Structured Development Plans",
        f"{train_nd:,} employees require targeted upskilling. Pairing L&D investments "
        "with clearly articulated 6-month milestone roadmaps measurably lowers stagnation.",
        icon_name="book",
    )
with ic:
    insight(
        "Manager Continuity Priority",
        "Employees with low manager stability scores show significantly higher promotion gap ratios. "
        "Minimizing unplanned manager transitions for high-risk cohorts protects sponsorship.",
        icon_name="managerial",
    )
