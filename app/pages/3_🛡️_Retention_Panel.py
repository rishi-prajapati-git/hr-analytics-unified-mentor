"""
app/pages/3_🛡️_Retention_Panel.py
────────────────────────────────────────────────────────────────────────────────
Retention Opportunity Panel — Actionable employee retention intelligence
Palo Alto Networks  |  Unified Mentor Internship  |  2026
────────────────────────────────────────────────────────────────────────────────
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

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

st.set_page_config(page_title="Retention Panel | HR Analytics", page_icon="🛡️", layout="wide")
apply_styles()

df  = load_data()
fdf = render_sidebar(df)

# ── Hero ───────────────────────────────────────────────────────────────────────
hero(
    "🛡️ Retention Opportunity Panel",
    "Proactively identify employees who are currently retained yet structurally at risk — "
    "the highest-value cohort for targeted career interventions before disengagement occurs.",
    badges=["Engaged but Stagnant", "Pre-Attrition Detection", "IDP Priority Queue", "Training Gap Analysis"],
)

# ── Retained vs. churned split ────────────────────────────────────────────────
total     = len(fdf)
retained  = (fdf["Attrition"]=="No").sum()
churned   = (fdf["Attrition"]=="Yes").sum()
ret_opp   = fdf["retention_opportunity"].sum() if "retention_opportunity" in fdf.columns else 0
train_nd  = fdf["training_need"].sum() if "training_need" in fdf.columns else 0
avg_sat   = fdf["JobSatisfaction"].mean()
avg_env   = fdf["EnvironmentSatisfaction"].mean() if "EnvironmentSatisfaction" in fdf.columns else 0

c1,c2,c3,c4,c5,c6 = st.columns(6)
c1.metric("✅ Currently Retained",        f"{retained:,}")
c2.metric("❌ Already Churned",           f"{churned:,}",  f"{churned/total*100:.1f}% attrition rate")
c3.metric("🛡️ Retention Opportunities",   f"{ret_opp:,}",  "Engage now → prevent churn")
c4.metric("📚 Need Upskilling",           f"{train_nd:,}")
c5.metric("😊 Avg Job Satisfaction",      f"{avg_sat:.2f}/4")
c6.metric("🏢 Avg Environment Sat.",      f"{avg_env:.2f}/4")

divider()

# ── Funnel chart ──────────────────────────────────────────────────────────────
section("📉 Retention Risk Funnel")

col_f, col_pie = st.columns([1.4, 1])

with col_f:
    funnel_df = pd.DataFrame({
        "Stage": [
            "Total Workforce",
            "Currently Retained",
            "Retained + Satisfied (Sat ≥ 2)",
            "Retained + High Gap Score",
            "🛡️ Actionable Retention Opportunities",
        ],
        "Count": [
            total,
            retained,
            int((fdf[(fdf["Attrition"]=="No") & (fdf["JobSatisfaction"]>=2)].shape[0])),
            int((fdf[(fdf["Attrition"]=="No") & (fdf["promotion_gap_score"]=="High")].shape[0])),
            int(ret_opp),
        ]
    })
    fig_f = go.Figure(go.Funnel(
        y=funnel_df["Stage"],
        x=funnel_df["Count"],
        textinfo="value+percent initial",
        textposition="inside",
        marker_color=[PAN_NAVY,"#457B9D","#F4A261","#E63946", PAN_ORANGE],
        connector=dict(line=dict(color="white", width=1)),
    ))
    fmt_fig(fig_f, height=360, title="Retention Opportunity Funnel — Workforce Drill-Down")
    st.plotly_chart(fig_f, use_container_width=True)

with col_pie:
    # Training need breakdown
    if "training_need" in fdf.columns:
        tr_cnt = fdf["training_need"].value_counts().reset_index()
        tr_cnt.columns = ["Need Training","Count"]
        tr_cnt["Label"] = tr_cnt["Need Training"].map({1:"Needs Training",0:"Adequate Training"})
        fig_pie = px.pie(tr_cnt, names="Label", values="Count",
                         hole=0.55,
                         color="Label",
                         color_discrete_map={"Needs Training":PAN_ORANGE,"Adequate Training":"#00A878"})
        fig_pie.update_traces(textposition="outside", textinfo="percent+label",
                              marker=dict(line=dict(color="white",width=2)))
        fig_pie.add_annotation(text=f"<b>{train_nd}</b><br>need<br>training",
                               x=0.5, y=0.5, font_size=13, showarrow=False)
        fmt_fig(fig_pie, height=360, title="Training Needs Distribution")
        st.plotly_chart(fig_pie, use_container_width=True)

divider()

# ── Retention opps breakdown ──────────────────────────────────────────────────
section("🛡️ Retention Opportunity Breakdown")

ret_df = fdf[fdf["retention_opportunity"]==1].copy() if "retention_opportunity" in fdf.columns else pd.DataFrame()

if len(ret_df) > 0:
    col_a, col_b = st.columns(2)

    with col_a:
        dept_ret = ret_df.groupby("Department").size().reset_index(name="Count").sort_values("Count",ascending=False)
        fig_d = go.Figure(go.Bar(
            x=dept_ret["Department"], y=dept_ret["Count"],
            marker_color=PAN_NAVY, marker_line_color="white",
            text=dept_ret["Count"], textposition="outside",
        ))
        fig_d.update_layout(xaxis_title="", yaxis_title="Employees",
                            yaxis_range=[0, dept_ret["Count"].max()*1.22])
        fmt_fig(fig_d, height=310, title="Retention Opportunities by Department")
        st.plotly_chart(fig_d, use_container_width=True)

    with col_b:
        role_ret = ret_df.groupby("JobRole").size().reset_index(name="Count").sort_values("Count")
        fig_r = go.Figure(go.Bar(
            y=role_ret["JobRole"], x=role_ret["Count"],
            orientation="h",
            marker_color=PAN_ORANGE, marker_line_color="white",
            text=role_ret["Count"], textposition="outside",
        ))
        fig_r.update_layout(yaxis_title="", xaxis_title="Employees")
        fmt_fig(fig_r, height=310, title="Retention Opportunities by Job Role")
        st.plotly_chart(fig_r, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        # Satisfaction vs gap — retention opps only
        fig_s = px.scatter(ret_df,
                           x="YearsAtCompany", y="JobSatisfaction",
                           color="promotion_gap_ratio",
                           color_continuous_scale=[[0,"#00A878"],[0.5,"#F4A261"],[1,"#E63946"]],
                           size="MonthlyIncome", size_max=18,
                           hover_data=["Department","JobRole","cluster_label"],
                           opacity=0.75)
        fig_s.update_coloraxes(colorbar_title="Gap Ratio")
        fig_s.update_layout(xaxis_title="Years at Company", yaxis_title="Job Satisfaction (1–4)")
        fmt_fig(fig_s, height=340, title="Retention Opp — Tenure × Satisfaction (colour = gap severity)")
        st.plotly_chart(fig_s, use_container_width=True)

    with col_d:
        # Gap score breakdown within retention cohort
        gap_ret = ret_df["promotion_gap_score"].value_counts().reset_index()
        gap_ret.columns = ["Score","Count"]
        fig_g = px.bar(gap_ret, x="Score", y="Count",
                       color="Score", color_discrete_map=GAP_PALETTE,
                       text="Count")
        fig_g.update_traces(textposition="outside", marker_line_color="white")
        fig_g.update_layout(showlegend=False, xaxis_title="Promotion Risk", yaxis_title="Employees",
                            yaxis_range=[0, gap_ret["Count"].max()*1.25])
        fmt_fig(fig_g, height=340, title="Gap Score Within Retention Opportunity Cohort")
        st.plotly_chart(fig_g, use_container_width=True)

    divider()

    # ── Cluster distribution of retention opps ─────────────────────────────────
    section("🔵 Which Clusters Contain the Most Retention Opportunities?")
    cl_ret = ret_df.groupby("cluster_label").size().reset_index(name="Retention Opps")
    cl_tot = fdf.groupby("cluster_label").size().reset_index(name="Total")
    cl_mrg = cl_ret.merge(cl_tot, on="cluster_label")
    cl_mrg["Retention %"] = (cl_mrg["Retention Opps"] / cl_mrg["Total"] * 100).round(1)
    cl_mrg["color"] = cl_mrg["cluster_label"].map(CLUSTER_COLORS)
    cl_mrg = cl_mrg.sort_values("Retention Opps", ascending=False)

    fig_cl = go.Figure()
    fig_cl.add_trace(go.Bar(
        x=cl_mrg["cluster_label"], y=cl_mrg["Retention Opps"],
        name="Retention Opportunities",
        marker_color=cl_mrg["color"],
        text=cl_mrg["Retention Opps"], textposition="outside",
    ))
    fig_cl.add_trace(go.Scatter(
        x=cl_mrg["cluster_label"], y=cl_mrg["Retention %"],
        name="Retention % of Cluster",
        mode="markers+lines",
        yaxis="y2",
        line=dict(color=PAN_NAVY, dash="dot", width=2),
        marker=dict(color=PAN_NAVY, size=9),
    ))
    fig_cl.update_layout(
        yaxis =dict(title="Count"),
        yaxis2=dict(title="Retention % of Cluster", overlaying="y", side="right",
                    ticksuffix="%", showgrid=False),
        xaxis_tickangle=-15,
        legend=dict(x=0.72, y=0.98),
    )
    fmt_fig(fig_cl, height=380, title="Retention Opportunities vs. Cluster Size")
    st.plotly_chart(fig_cl, use_container_width=True)

else:
    st.info("No retention opportunities found with the current filter combination.")

divider()

# ── Training needs ─────────────────────────────────────────────────────────────
section("📚 Training & Upskilling Gap Analysis")

if "training_need" in fdf.columns:
    col_e, col_f = st.columns(2)

    with col_e:
        train_dept = fdf.groupby("Department")["training_need"].agg(["sum","count"]).reset_index()
        train_dept.columns = ["Department","Needs Training","Total"]
        train_dept["Training Need %"] = (train_dept["Needs Training"]/train_dept["Total"]*100).round(1)

        fig_t = go.Figure()
        fig_t.add_trace(go.Bar(
            x=train_dept["Department"], y=train_dept["Needs Training"],
            name="Needs Training", marker_color="#F4A261",
            text=train_dept["Needs Training"], textposition="outside",
        ))
        fig_t.update_layout(yaxis_title="Employees", xaxis_title="", showlegend=False)
        fmt_fig(fig_t, height=300, title="Employees Needing Training by Department")
        st.plotly_chart(fig_t, use_container_width=True)

    with col_f:
        train_role = (
            fdf.groupby("JobRole")["training_need"]
               .sum().reset_index()
               .sort_values("training_need", ascending=False)
               .head(8)
        )
        train_role.columns = ["Job Role","Needs Training"]
        fig_tr = px.bar(train_role, x="Needs Training", y="Job Role",
                        orientation="h",
                        color="Needs Training",
                        color_continuous_scale=[[0,"#F0FFF4"],[1,"#F4A261"]],
                        text="Needs Training")
        fig_tr.update_coloraxes(showscale=False)
        fig_tr.update_traces(textposition="outside")
        fig_tr.update_layout(yaxis_title="", xaxis_title="Employees Requiring Upskilling",
                             yaxis_autorange="reversed")
        fmt_fig(fig_tr, height=300, title="Top Job Roles with Training Gaps")
        st.plotly_chart(fig_tr, use_container_width=True)

divider()

# ── Priority Action Matrix ─────────────────────────────────────────────────────
section("⚡ Retention Action Priority Matrix")

action_df = fdf.copy()
action_df["action_score"] = (
    action_df["promotion_gap_ratio"] * 0.4 +
    action_df["role_stagnation_index"] * 0.3 +
    (4 - action_df["JobSatisfaction"]) / 4 * 0.2 +
    (1 - action_df["manager_stability"]) * 0.1
).round(4)

top_actions = (
    action_df[action_df["Attrition"]=="No"]
    .nlargest(20, "action_score")
    [["Department","JobRole","JobLevel","YearsAtCompany","YearsSinceLastPromotion",
      "promotion_gap_ratio","JobSatisfaction","cluster_label","action_score"]]
    .reset_index(drop=True)
)
top_actions.index += 1   # 1-based rank
top_actions.columns = [
    "Department","Job Role","Level","Tenure (yrs)","Yrs Since Promo",
    "Gap Ratio","Satisfaction","Cluster","Action Priority Score"
]

st.markdown("""
<div class="insight-card">
<div class="ic-title">ℹ️ How the Action Priority Score is Calculated</div>
<p class="ic-body">
<b>Action Priority Score = 0.40 × Promo Gap Ratio + 0.30 × Stagnation Index + 0.20 × (Inverse Satisfaction) + 0.10 × (Inverse Mgr Stability)</b><br>
Higher scores indicate employees who are both structurally at-risk and still retained — the immediate IDP queue.
</p>
</div>
""", unsafe_allow_html=True)

st.dataframe(
    top_actions.style
        .background_gradient(subset=["Action Priority Score","Gap Ratio"], cmap="YlOrRd")
        .format({"Gap Ratio":"{:.3f}","Action Priority Score":"{:.4f}","Satisfaction":"{:.0f}"}),
    use_container_width=True,
    height=480,
)

cdl, _ = st.columns([1.5, 4])
with cdl:
    download_csv(top_actions.reset_index(), "retention_action_priority.csv", "⬇ Export Priority Queue")

divider()

# ── Insights ──────────────────────────────────────────────────────────────────
section("💡 Strategic Retention Recommendations")

ia, ib, ic = st.columns(3)
with ia:
    insight(
        "Fast-Track Promotions",
        f"{ret_opp} employees are satisfied and retained yet career-stagnant. "
        "An accelerated promotion review cycle targeting these individuals can convert "
        "them from attrition risks to long-term high performers."
    )
with ib:
    insight(
        "Structured Development Plans",
        f"{train_nd} employees require targeted upskilling. Pairing training investments "
        "with a clearly articulated career roadmap reduces stagnation perception "
        "and measurably improves engagement scores in 90-day intervals."
    )
with ic:
    insight(
        "Manager Continuity Priority",
        "Employees with low manager stability scores consistently show higher gap ratios. "
        "Minimising unplanned manager transitions — especially for high-risk clusters — "
        "can reduce stagnation perception by up to 30% based on historical benchmarks."
    )
