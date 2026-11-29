"""
app/main.py  ·  Executive Overview
────────────────────────────────────────────────────────────────────────────────
Career Progression & Promotion Gap Analysis — Retention Optimization Dashboard
Palo Alto Networks  |  Unified Mentor Internship  |  Rishi Prajapati  |  2026
────────────────────────────────────────────────────────────────────────────────
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.utils import (
    CLUSTER_COLORS,
    GAP_PALETTE,
    PAN_NAVY,
    PAN_ORANGE,
    RISK_PALETTE,
    alert,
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

setup_page("Executive Overview | PAN HR Analytics")

# ── Data ───────────────────────────────────────────────────────────────────────
df = load_data()
fdf = render_sidebar(df)
empty_state_guard(fdf)

# ── Hero ───────────────────────────────────────────────────────────────────────
hero(
    "Career Progression & Promotion Gap Analysis",
    "Retention Optimization & Attrition Intelligence · Palo Alto Networks · Unified Mentor Internship",
    badges=[
        "K-Means Clustering (K=5)",
        "Random Forest Attrition AI",
        "Promotion Gap Scoring",
        "Pre-Attrition Retention",
    ],
)

tab_dash, tab_ps, tab_roi = st.tabs(
    ["Executive Dashboard", "Problem Statement & ML Pipeline", "HR Recommendations & ROI"]
)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: EXECUTIVE DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
with tab_dash:
    att_rate = safe_pct((fdf["Attrition"] == "Yes").sum(), len(fdf))
    all_att = safe_pct((df["Attrition"] == "Yes").sum(), len(df))
    high_risk = int((fdf["promotion_gap_score"] == "High").sum())
    ret_opp = int(fdf["retention_opportunity"].sum()) if "retention_opportunity" in fdf.columns else 0
    ml_high = (
        int((fdf["attrition_risk_category"] == "High Risk").sum())
        if "attrition_risk_category" in fdf.columns
        else 0
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Workforce", f"{len(fdf):,}", f"{len(fdf) - len(df):+,} vs. org")
    c2.metric("Attrition Rate", f"{att_rate:.1f}%", f"{att_rate - all_att:+.1f}% vs. avg")
    c3.metric("High Stagnation Risk", f"{high_risk:,}", f"{safe_pct(high_risk, len(fdf)):.1f}% of cohort")
    c4.metric("Retention Opps", f"{ret_opp:,}", "Satisfied yet stalled")
    c5.metric("ML High Attrition Risk", f"{ml_high:,}", "RF prob > 60%")

    st.markdown("<br>", unsafe_allow_html=True)

    c6, c7, c8, c9, c10 = st.columns(5)
    c6.metric("Career Clusters", f"{fdf['cluster_label'].nunique()}")
    c7.metric("Avg Promotion Gap", f"{safe_mean(fdf['YearsSinceLastPromotion']):.1f} yrs")
    c8.metric("Avg Company Tenure", f"{safe_mean(fdf['YearsAtCompany']):.1f} yrs")
    c9.metric("Avg Monthly Income", f"${safe_mean(fdf['MonthlyIncome']):,.0f}")
    c10.metric("Avg Job Satisfaction", f"{safe_mean(fdf['JobSatisfaction']):.2f} / 4")

    divider()

    # ── Charts Row A ───────────────────────────────────────────────────────────
    section("Workforce Composition at a Glance", icon_name="overview")
    ca1, ca2, ca3 = st.columns([1.05, 1.05, 1.9])

    with ca1:
        att_cnt = fdf["Attrition"].value_counts().reset_index()
        att_cnt.columns = ["Status", "Count"]
        fig = px.pie(
            att_cnt,
            names="Status",
            values="Count",
            hole=0.62,
            color="Status",
            color_discrete_map={"Yes": "#E63946", "No": "#00A878"},
        )
        fig.update_traces(
            textposition="outside",
            textinfo="percent+label",
            marker=dict(line=dict(color="white", width=2)),
        )
        fig.add_annotation(
            text=f"<b>{att_rate:.1f}%</b><br><span style='font-size:10px'>Attrition</span>",
            x=0.5,
            y=0.5,
            font_size=15,
            showarrow=False,
        )
        fmt_fig(fig, height=320, title="Overall Attrition")
        st.plotly_chart(fig, use_container_width=True)

    with ca2:
        gap_cnt = (
            fdf["promotion_gap_score"]
            .value_counts()
            .reindex(["High", "Medium", "Low"], fill_value=0)
            .reset_index()
        )
        gap_cnt.columns = ["Score", "Count"]
        fig2 = px.pie(
            gap_cnt,
            names="Score",
            values="Count",
            hole=0.62,
            color="Score",
            color_discrete_map=GAP_PALETTE,
        )
        fig2.update_traces(
            textposition="outside",
            textinfo="percent+label",
            marker=dict(line=dict(color="white", width=2)),
        )
        high_pct = safe_pct((fdf["promotion_gap_score"] == "High").sum(), len(fdf))
        fig2.add_annotation(
            text=f"<b>{high_pct:.0f}%</b><br><span style='font-size:10px'>High Risk</span>",
            x=0.5,
            y=0.5,
            font_size=15,
            showarrow=False,
        )
        fmt_fig(fig2, height=320, title="Promotion Gap Score")
        st.plotly_chart(fig2, use_container_width=True)

    with ca3:
        sun_df = fdf.groupby(["cluster_label", "Department"]).size().reset_index(name="Count")
        fig3 = px.sunburst(
            sun_df,
            path=["cluster_label", "Department"],
            values="Count",
            color="cluster_label",
            color_discrete_map=CLUSTER_COLORS,
        )
        fig3.update_traces(textfont_size=11, insidetextorientation="radial")
        fmt_fig(fig3, height=320, title="Cluster x Department Breakdown")
        st.plotly_chart(fig3, use_container_width=True)

    divider()

    # ── Charts Row B ───────────────────────────────────────────────────────────
    section("Attrition & Stagnation Diagnostics", icon_name="promotion")
    cb1, cb2 = st.columns(2)

    with cb1:
        dept_att = fdf.groupby(["Department", "Attrition"]).size().reset_index(name="Count")
        fig4 = px.bar(
            dept_att,
            x="Department",
            y="Count",
            color="Attrition",
            barmode="group",
            color_discrete_map={"Yes": "#E63946", "No": "#00A878"},
            text="Count",
        )
        fig4.update_traces(
            textposition="outside",
            textfont_size=10,
            marker_line_color="white",
            marker_line_width=1.2,
        )
        fmt_fig(fig4, height=340, title="Attrition Count by Department")
        st.plotly_chart(fig4, use_container_width=True)

    with cb2:
        cl_gap = (
            fdf.groupby("cluster_label")["promotion_gap_ratio"]
            .mean()
            .reset_index()
            .sort_values("promotion_gap_ratio", ascending=True)
        )
        cl_gap["color"] = cl_gap["cluster_label"].map(CLUSTER_COLORS)
        fig5 = go.Figure(
            go.Bar(
                x=cl_gap["promotion_gap_ratio"],
                y=cl_gap["cluster_label"],
                orientation="h",
                marker_color=cl_gap["color"],
                marker_line_color="white",
                marker_line_width=1.2,
                text=cl_gap["promotion_gap_ratio"].map("{:.3f}".format),
                textposition="outside",
            )
        )
        fmt_fig(fig5, height=340, title="Avg Promotion Gap Ratio by Cluster")
        fig5.update_layout(
            xaxis_title="Promotion Gap Ratio",
            yaxis_title="",
            xaxis_range=[0, max(0.1, cl_gap["promotion_gap_ratio"].max() * 1.18)],
        )
        st.plotly_chart(fig5, use_container_width=True)

    divider()

    # ── Charts Row C ───────────────────────────────────────────────────────────
    section("Stagnation Intelligence — Feature Relationships", icon_name="cluster")
    cc1, cc2 = st.columns(2)

    with cc1:
        fig6 = px.scatter(
            fdf,
            x="YearsAtCompany",
            y="promotion_gap_ratio",
            color="Attrition",
            color_discrete_map={"Yes": "#E63946", "No": "#00A878"},
            symbol="promotion_gap_score",
            size="MonthlyIncome",
            size_max=14,
            hover_data=["Department", "JobRole", "cluster_label"],
            opacity=0.7,
        )
        fmt_fig(fig6, height=360, title="Tenure vs. Promotion Gap — Colored by Attrition")
        fig6.update_layout(xaxis_title="Years at Company", yaxis_title="Promotion Gap Ratio")
        st.plotly_chart(fig6, use_container_width=True)

    with cc2:
        order = list(CLUSTER_COLORS.keys())
        fig7 = px.box(
            fdf,
            x="cluster_label",
            y="MonthlyIncome",
            color="cluster_label",
            color_discrete_map=CLUSTER_COLORS,
            category_orders={"cluster_label": order},
            notched=True,
            points="outliers",
        )
        fig7.update_layout(
            xaxis_tickangle=-20,
            xaxis_title="",
            yaxis_title="Monthly Income ($)",
            showlegend=False,
        )
        fmt_fig(fig7, height=360, title="Income Distribution by Career Cluster")
        st.plotly_chart(fig7, use_container_width=True)

    divider()

    # ── Risk Scorecard ─────────────────────────────────────────────────────────
    section("Cluster Risk Scorecard", icon_name="target")

    agg_spec = dict(
        Employees=("cluster_label", "count"),
        Attrition_Rate_Pct=("Attrition_num", lambda x: x.mean() * 100),
        Avg_Promo_Gap=("promotion_gap_ratio", "mean"),
        Avg_Stagnation=("role_stagnation_index", "mean"),
        Avg_Mgr_Stability=("manager_stability", "mean"),
        High_Risk_Count=("promotion_gap_score", lambda x: (x == "High").sum()),
        Retention_Opps=("retention_opportunity", "sum"),
    )
    if "attrition_risk_score" in fdf.columns:
        agg_spec["Avg_ML_Risk_Pct"] = ("attrition_risk_score", lambda x: x.mean() * 100)

    risk_df = fdf.groupby("cluster_label").agg(**agg_spec).round(3).reset_index()
    col_names = [
        "Career Cluster",
        "Employees",
        "Attrition Rate (%)",
        "Avg Promo Gap",
        "Avg Stagnation Idx",
        "Avg Mgr Stability",
        "High-Gap Count",
        "Retention Opps",
    ]
    fmt_map = {
        "Attrition Rate (%)": "{:.1f}%",
        "Avg Promo Gap": "{:.3f}",
        "Avg Stagnation Idx": "{:.3f}",
        "Avg Mgr Stability": "{:.3f}",
    }
    if "Avg_ML_Risk_Pct" in risk_df.columns:
        col_names.append("Avg ML Risk (%)")
        fmt_map["Avg ML Risk (%)"] = "{:.1f}%"

    risk_df.columns = col_names
    risk_df = risk_df.sort_values("Attrition Rate (%)", ascending=False)

    st.dataframe(
        risk_df.style.background_gradient(
            subset=["Attrition Rate (%)", "Avg Promo Gap", "Avg Stagnation Idx"], cmap="RdYlGn_r"
        )
        .background_gradient(subset=["Avg Mgr Stability"], cmap="RdYlGn")
        .format(fmt_map),
        use_container_width=True,
    )
    col_dl, _ = st.columns([1.4, 4])
    with col_dl:
        download_csv(risk_df, "cluster_risk_scorecard.csv", "Export Scorecard CSV")

    divider()

    # ── Insight Banners ────────────────────────────────────────────────────────
    section("Executive Insights", icon_name="spark")
    ia, ib, ic = st.columns(3)

    with ia:
        alert(
            "critical",
            f"""
            <b>Critical Stagnation Pool</b><br>
            <b>{high_risk:,}</b> employees ({safe_pct(high_risk, len(fdf)):.1f}%) carry a <b>High</b> promotion gap score,
            indicating both career stagnation and elevated attrition risk. Immediate intervention pathways are recommended.
            """,
        )
    with ib:
        med_risk = int((fdf["promotion_gap_score"] == "Medium").sum())
        alert(
            "warning",
            f"""
            <b>Emerging Risk Segment</b><br>
            <b>{med_risk:,}</b> employees show moderate stagnation signals. Without proactive career
            path clarification, this segment is likely to migrate into the high-risk tier within 6–12 months.
            """,
        )
    with ic:
        alert(
            "success",
            f"""
            <b>Actionable Retention Window</b><br>
            <b>{ret_opp:,}</b> employees are currently retained <i>and</i> satisfied, yet stagnation-stalled —
            the ideal cohort for fast-track promotions, stretch assignments, or lateral mobility.
            """,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: PROBLEM STATEMENT & ML PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_ps:
    section("Problem Statement — Palo Alto Networks HR Analytics", icon_name="book")
    st.markdown(
        """
        Traditional HR attrition models focus only on **"WHO might leave."**
        This platform answers **"WHY employees eventually disengage"** — uncovering promotion stagnation,
        role immobility, and training gaps before resignation occurs.
        """
    )

    ps_df = pd.DataFrame(
        [
            ("No data-driven view of career progression", "Promotions granted reactively instead of strategically"),
            ("No identification of promotion-stalled talent", "High-performing contributors quietly disengage and leave"),
            ("Lack of pre-attrition early warning signals", "HR intervenes only after resignation letters arrive"),
            ("Generic one-size-fits-all retention plans", "Wasted L&D budgets and unaddressed department hotspots"),
        ],
        columns=["Organisational Gap", "Business Impact"],
    )
    st.dataframe(ps_df, use_container_width=True, hide_index=True)

    divider()
    section("Engineered Career Health Metrics", icon_name="ml")
    m1, m2 = st.columns(2)
    with m1:
        insight(
            "Promotion Gap Ratio",
            "<code>YearsSinceLastPromotion / (YearsAtCompany + 1)</code><br>"
            "Measures the fraction of an employee's tenure spent waiting for a promotion. "
            "Values >= 0.50 indicate severe promotion delay.",
            icon_name="promotion",
        )
        insight(
            "Training Intensity Score",
            "<code>TrainingTimesLastYear / (YearsAtCompany + 1)</code><br>"
            "Captures annual upskilling investment normalized by tenure. Bottom-quartile employees "
            "with >3 years tenure are flagged for L&D intervention.",
            icon_name="book",
        )
    with m2:
        insight(
            "Role Stagnation Index",
            "<code>YearsInCurrentRole / (YearsAtCompany + 1)</code><br>"
            "Tracks how long an employee has remained in the exact same designation without lateral or upward rotation.",
            icon_name="level",
        )
        insight(
            "Manager Stability Index",
            "<code>YearsWithCurrManager / (YearsAtCompany + 1)</code><br>"
            "Quantifies leadership continuity. Frequent manager changes disrupt sponsorship and promotion advocacy.",
            icon_name="managerial",
        )

    divider()
    section("5-Stage End-to-End Architecture", icon_name="cluster")
    arch_df = pd.DataFrame(
        [
            ("1. Ingestion & Validation", "1,470 IBM HR Records · 35 Columns · 0 Missing Values"),
            ("2. Feature Engineering", "4 Career Health Ratios + Income/Tenure + Composite Satisfaction"),
            ("3. Unsupervised Segmentation", "StandardScaler + PCA (2D) + K-Means (K=5, Silhouette=0.2045)"),
            ("4. Scoring & Retention Flags", "High/Med/Low Gap Score + 172 Retention Opps + 341 Training Gaps"),
            ("5. Supervised Attrition AI", "Random Forest Classifier (26 Features · 5-Fold CV ROC-AUC = 0.798)"),
        ],
        columns=["Pipeline Stage", "Implementation & Verified Output"],
    )
    st.dataframe(arch_df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: HR RECOMMENDATIONS & ROI SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
with tab_roi:
    section("Retention ROI & Turnover Cost Savings Simulator", icon_name="target")

    sim1, sim2, sim3 = st.columns(3)
    with sim1:
        avg_replace_cost = st.slider(
            "Avg Cost to Replace 1 Employee ($)",
            min_value=10000,
            max_value=80000,
            value=28000,
            step=2000,
        )
    with sim2:
        save_rate_pct = st.slider(
            "Target Retention Intervention Success (%)",
            min_value=10,
            max_value=80,
            value=45,
            step=5,
        )
    with sim3:
        program_cost_per_emp = st.slider(
            "IDP / Upskilling Cost per Employee ($)",
            min_value=500,
            max_value=10000,
            value=2500,
            step=500,
        )

    target_pool = ret_opp if ret_opp > 0 else 1
    employees_saved = round(target_pool * (save_rate_pct / 100.0))
    gross_savings = employees_saved * avg_replace_cost
    program_cost = target_pool * program_cost_per_emp
    net_savings = gross_savings - program_cost
    roi_pct = safe_pct(net_savings, program_cost)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Target Retention Pool", f"{target_pool:,} employees")
    r2.metric("Projected Lives Retained", f"{employees_saved:,} employees")
    r3.metric("Projected Net Savings", f"${net_savings:,.0f}")
    r4.metric("Program ROI", f"{roi_pct:,.0f}%")

    divider()
    section("Actionable HR Intervention Playbooks", icon_name="retention")
    p1, p2 = st.columns(2)
    with p1:
        insight(
            "1. Immediate Promotion Reviews (30-Day Sprint)",
            "Initiate structured promotion & compensation equity panels for the <b>259 High-Gap</b> employees, "
            "prioritizing the <b>172 Retention Opportunity</b> cohort who remain satisfied today.",
            icon_name="promotion",
        )
        insight(
            "2. Early-Career Onboarding Shield",
            "Cluster 1 (<b>Early-Career Explorers</b>, <1 yr tenure) exhibits the highest attrition at <b>33.2%</b>. "
            "Pair 30-60-90 day check-ins with dedicated peer mentors to curb first-year turnover.",
            icon_name="retention",
        )
        insight(
            "3. Mandatory 4-Year Role Rotation Policy",
            "Introduce lateral growth & stretch-assignment rotations for employees exceeding 4 years in the same role.",
            icon_name="level",
        )
    with p2:
        insight(
            "4. Targeted L&D Upskilling Tracks",
            "Enroll the <b>341 training-deficient employees</b> into role-aligned technical and leadership academies "
            "to rebuild career momentum.",
            icon_name="book",
        )
        insight(
            "5. Sales & Overtime Burnout Guardrails",
            "Sales leads department attrition at <b>20.6%</b>, while overtime multiplies departure risk. "
            "Cap sustained overtime and tie manager KPIs to team retention & stability.",
            icon_name="overtime",
        )

divider()

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align:center; color:#9CA3AF; font-size:0.78rem; padding:10px 0 4px 0;">
        Career Progression & Promotion Gap Analysis &nbsp;·&nbsp; Palo Alto Networks &nbsp;·&nbsp;
        Unified Mentor Internship &nbsp;·&nbsp; Rishi Prajapati &nbsp;·&nbsp; 2026
    </div>
    """,
    unsafe_allow_html=True,
)
