"""
app/pages/5_🤖_ML_Prediction.py
────────────────────────────────────────────────────────────────────────────────
ML Attrition Prediction, What-If Intervention Simulator & Model Diagnostics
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
    CLUSTER_COLORS,
    CLUSTER_NAMES,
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
    load_models,
    render_sidebar,
    safe_mean,
    safe_pct,
    section,
    setup_page,
)

setup_page("ML Attrition Predictor | PAN HR Analytics")

df = load_data()
fdf = render_sidebar(df)
empty_state_guard(fdf)
models = load_models()

rf_model = models.get("rf")
rf_features = models.get("rf_features")
encoders = models.get("encoders") or {}
metrics = models.get("metrics") or {}
scaler = models.get("scaler")
kmeans = models.get("kmeans")

# ── Hero ───────────────────────────────────────────────────────────────────────
hero(
    "ML Attrition Risk & What-If Simulator",
    "Supervised Random Forest attrition risk scoring (5-Fold CV ROC-AUC = 0.798) combined with "
    "unsupervised K-Means career segmentation and real-time HR intervention simulation.",
    badges=[
        "Random Forest (200 Trees)",
        "26 Predictive Features",
        "5-Fold CV AUC: 0.798",
        "Live What-If Simulator",
    ],
    icon_name="ml",
)

if rf_model is None or rf_features is None:
    st.error("Trained ML model artifacts not found. Run `python run_pipeline.py` first.")
    st.stop()


def _encode_val(col_name: str, val: str, fallback_sorted: list[str]) -> int:
    le = encoders.get(col_name)
    if le is not None and val in le.classes_:
        return int(le.transform([val])[0])
    return fallback_sorted.index(val) if val in fallback_sorted else 0


def _build_feature_row(inputs: dict) -> tuple[pd.DataFrame, dict]:
    yac = inputs["YearsAtCompany"]
    pgr = inputs["YearsSinceLastPromotion"] / (yac + 1.0)
    rsi = inputs["YearsInCurrentRole"] / (yac + 1.0)
    tis = inputs["TrainingTimesLastYear"] / (yac + 1.0)
    ms = inputs["YearsWithCurrManager"] / (yac + 1.0)

    row = {
        "Age": inputs["Age"],
        "MonthlyIncome": inputs["MonthlyIncome"],
        "YearsAtCompany": yac,
        "YearsSinceLastPromotion": inputs["YearsSinceLastPromotion"],
        "YearsInCurrentRole": inputs["YearsInCurrentRole"],
        "YearsWithCurrManager": inputs["YearsWithCurrManager"],
        "TrainingTimesLastYear": inputs["TrainingTimesLastYear"],
        "JobSatisfaction": inputs["JobSatisfaction"],
        "PerformanceRating": inputs["PerformanceRating"],
        "WorkLifeBalance": inputs["WorkLifeBalance"],
        "JobLevel": inputs["JobLevel"],
        "JobInvolvement": inputs["JobInvolvement"],
        "EnvironmentSatisfaction": inputs["EnvironmentSatisfaction"],
        "RelationshipSatisfaction": inputs["RelationshipSatisfaction"],
        "DistanceFromHome": inputs["DistanceFromHome"],
        "NumCompaniesWorked": inputs["NumCompaniesWorked"],
        "TotalWorkingYears": inputs["TotalWorkingYears"],
        "PercentSalaryHike": inputs["PercentSalaryHike"],
        "promotion_gap_ratio": pgr,
        "role_stagnation_index": rsi,
        "training_intensity_score": tis,
        "manager_stability": ms,
        "OverTime": _encode_val("OverTime", inputs["OverTime"], ["No", "Yes"]),
        "BusinessTravel_encoded": _encode_val(
            "BusinessTravel",
            inputs["BusinessTravel"],
            ["Non-Travel", "Travel_Frequently", "Travel_Rarely"],
        ),
        "Department_encoded": _encode_val(
            "Department",
            inputs["Department"],
            ["Human Resources", "Research & Development", "Sales"],
        ),
        "MaritalStatus_encoded": _encode_val(
            "MaritalStatus",
            inputs["MaritalStatus"],
            ["Divorced", "Married", "Single"],
        ),
    }

    derived = {
        "promotion_gap_ratio": pgr,
        "role_stagnation_index": rsi,
        "training_intensity_score": tis,
        "manager_stability": ms,
    }
    return pd.DataFrame([row])[rf_features], derived


def _predict_employee(inputs: dict) -> dict:
    x_row, derived = _build_feature_row(inputs)
    prob = float(rf_model.predict_proba(x_row)[0, 1])

    if prob >= 0.60:
        tier = "High Risk"
    elif prob >= 0.30:
        tier = "Medium Risk"
    else:
        tier = "Low Risk"

    cluster_lbl = "Fast-Track Performers"
    if scaler is not None and kmeans is not None:
        clust_feats = [
            "promotion_gap_ratio",
            "role_stagnation_index",
            "training_intensity_score",
            "manager_stability",
            "YearsAtCompany",
            "JobLevel",
            "JobSatisfaction",
            "PerformanceRating",
            "TrainingTimesLastYear",
        ]
        c_scaled = scaler.transform(x_row[clust_feats])
        cid = int(kmeans.predict(c_scaled)[0])
        cluster_lbl = CLUSTER_NAMES.get(cid, f"Cluster {cid}")

    pgr, rsi = derived["promotion_gap_ratio"], derived["role_stagnation_index"]
    if pgr >= 0.5 and rsi >= 0.5:
        gap_score = "High"
    elif pgr >= 0.3 or rsi >= 0.3:
        gap_score = "Medium"
    else:
        gap_score = "Low"

    return {
        "prob": prob,
        "tier": tier,
        "cluster": cluster_lbl,
        "gap_score": gap_score,
        **derived,
    }


tab_sim, tab_perf, tab_watch = st.tabs(
    ["Live Predictor & What-If Simulator", "Model Performance & Feature Importance", "High-Risk Retained Watchlist"]
)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: LIVE PREDICTOR & WHAT-IF SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
with tab_sim:
    section("Employee Profile Inputs", icon_name="managerial")

    PRESETS = {
        "Promotion-Stalled Sales Rep": {
            "age": 32, "dept": "Sales", "marital": "Single", "travel": "Travel_Frequently",
            "ot": "Yes", "dist": 18, "lvl": 2, "inc": 4200, "hike": 12, "twy": 8,
            "ncw": 2, "perf": 3, "yac": 6, "yslp": 5, "yicr": 5, "ywcm": 1, "train": 1,
            "js": 2, "es": 2, "rs": 3, "wlb": 2, "ji": 3,
        },
        "Early-Career New Hire (<1 yr)": {
            "age": 24, "dept": "Research & Development", "marital": "Single", "travel": "Travel_Frequently",
            "ot": "Yes", "dist": 22, "lvl": 1, "inc": 2400, "hike": 11, "twy": 1,
            "ncw": 1, "perf": 3, "yac": 0, "yslp": 0, "yicr": 0, "ywcm": 0, "train": 3,
            "js": 2, "es": 1, "rs": 2, "wlb": 2, "ji": 2,
        },
        "Stable Long-Term Contributor": {
            "age": 46, "dept": "Research & Development", "marital": "Married", "travel": "Travel_Rarely",
            "ot": "No", "dist": 5, "lvl": 4, "inc": 15200, "hike": 16, "twy": 22,
            "ncw": 1, "perf": 4, "yac": 19, "yslp": 2, "yicr": 8, "ywcm": 8, "train": 3,
            "js": 4, "es": 4, "rs": 4, "wlb": 3, "ji": 4,
        },
    }
    preset_choice = st.radio(
        "Quick Scenario Preset",
        list(PRESETS.keys()),
        horizontal=True,
    )
    p = PRESETS[preset_choice]

    dept_list = sorted(df["Department"].unique().tolist())
    mar_list = sorted(df["MaritalStatus"].unique().tolist())
    trv_list = sorted(df["BusinessTravel"].unique().tolist())

    c_a, c_b, c_c, c_d = st.columns(4)
    with c_a:
        age = st.slider("Age", 18, 60, p["age"])
        dept = st.selectbox("Department", dept_list, index=dept_list.index(p["dept"]) if p["dept"] in dept_list else 0)
        marital = st.selectbox("Marital Status", mar_list, index=mar_list.index(p["marital"]) if p["marital"] in mar_list else 0)
        travel = st.selectbox("Business Travel", trv_list, index=trv_list.index(p["travel"]) if p["travel"] in trv_list else 0)
        overtime = st.selectbox("OverTime", ["Yes", "No"], index=0 if p["ot"] == "Yes" else 1)
        dist = st.slider("Distance From Home (km)", 1, 29, p["dist"])

    with c_b:
        job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5], index=p["lvl"] - 1)
        income = st.number_input("Monthly Income ($)", min_value=1000, max_value=25000, value=p["inc"], step=250)
        hike = st.slider("Last Salary Hike (%)", 11, 25, p["hike"])
        total_work = st.slider("Total Working Years", 0, 40, p["twy"])
        num_comp = st.slider("Num Companies Worked", 0, 9, p["ncw"])
        perf = st.selectbox("Performance Rating", [3, 4], index=0 if p["perf"] == 3 else 1)

    with c_c:
        yac = st.slider("Years at Company", 0, 40, p["yac"])
        yslp = st.slider("Years Since Last Promotion", 0, 15, p["yslp"])
        yicr = st.slider("Years in Current Role", 0, 18, p["yicr"])
        ywcm = st.slider("Years With Current Manager", 0, 17, p["ywcm"])
        train = st.slider("Training Times Last Year", 0, 6, p["train"])

    with c_d:
        job_sat = st.slider("Job Satisfaction (1–4)", 1, 4, p["js"])
        env_sat = st.slider("Environment Satisfaction (1–4)", 1, 4, p["es"])
        rel_sat = st.slider("Relationship Satisfaction (1–4)", 1, 4, p["rs"])
        wlb = st.slider("Work-Life Balance (1–4)", 1, 4, p["wlb"])
        job_inv = st.slider("Job Involvement (1–4)", 1, 4, p["ji"])

    emp_inputs = {
        "Age": age,
        "Department": dept,
        "MaritalStatus": marital,
        "BusinessTravel": travel,
        "OverTime": overtime,
        "DistanceFromHome": dist,
        "JobLevel": job_level,
        "MonthlyIncome": income,
        "PercentSalaryHike": hike,
        "TotalWorkingYears": total_work,
        "NumCompaniesWorked": num_comp,
        "PerformanceRating": perf,
        "YearsAtCompany": yac,
        "YearsSinceLastPromotion": yslp,
        "YearsInCurrentRole": yicr,
        "YearsWithCurrManager": ywcm,
        "TrainingTimesLastYear": train,
        "JobSatisfaction": job_sat,
        "EnvironmentSatisfaction": env_sat,
        "RelationshipSatisfaction": rel_sat,
        "WorkLifeBalance": wlb,
        "JobInvolvement": job_inv,
    }

    res = _predict_employee(emp_inputs)
    divider()

    section("Real-Time Prediction & Career Trajectory Output", icon_name="ml")
    g_col, info_col = st.columns([1.15, 1.35])

    with g_col:
        gauge_color = RISK_PALETTE.get(res["tier"], PAN_ORANGE)
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=round(res["prob"] * 100, 1),
                number={"suffix": "%", "font": {"size": 40, "color": PAN_NAVY}},
                title={"text": f"<b>Attrition Probability ({res['tier']})</b>", "font": {"size": 14, "color": PAN_NAVY}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": gauge_color},
                    "steps": [
                        {"range": [0, 30], "color": "#ECFDF5"},
                        {"range": [30, 60], "color": "#FFFBEB"},
                        {"range": [60, 100], "color": "#FEF2F2"},
                    ],
                    "threshold": {"line": {"color": PAN_NAVY, "width": 3}, "thickness": 0.75, "value": 60},
                },
            )
        )
        fmt_fig(fig_g, height=300)
        st.plotly_chart(fig_g, use_container_width=True)

    with info_col:
        r1, r2 = st.columns(2)
        r1.metric("Assigned Career Cluster", res["cluster"])
        r2.metric("Promotion Gap Score", res["gap_score"])
        r3, r4 = st.columns(2)
        r3.metric("Promo Gap Ratio", f"{res['promotion_gap_ratio']:.3f}")
        r4.metric("Role Stagnation Index", f"{res['role_stagnation_index']:.3f}")

        if res["tier"] == "High Risk":
            alert(
                "critical",
                "<b>Immediate Retention Intervention Needed:</b> Predicted attrition probability exceeds 60%. "
                "Prioritize promotion review, overtime reduction, and manager 1-on-1 alignment.",
            )
        elif res["tier"] == "Medium Risk":
            alert(
                "warning",
                "<b>Moderate Flight Risk:</b> Monitor career progression closely and schedule an IDP milestone review.",
            )
        else:
            alert(
                "success",
                "<b>Low Attrition Risk:</b> Employee profile shows healthy stability and retention likelihood.",
            )

    divider()

    # ── What-If Intervention Simulator ─────────────────────────────────────────
    section("What-If HR Intervention Simulator", icon_name="spark")

    scen_promo = {**emp_inputs, "YearsSinceLastPromotion": 0, "JobLevel": min(5, job_level + 1)}
    scen_ot = {**emp_inputs, "OverTime": "No", "WorkLifeBalance": min(4, wlb + 1)}
    scen_ld = {**emp_inputs, "TrainingTimesLastYear": max(4, train + 2), "JobSatisfaction": min(4, job_sat + 1)}
    scen_all = {
        **emp_inputs,
        "YearsSinceLastPromotion": 0,
        "JobLevel": min(5, job_level + 1),
        "OverTime": "No",
        "WorkLifeBalance": min(4, wlb + 1),
        "TrainingTimesLastYear": max(4, train + 2),
        "JobSatisfaction": min(4, job_sat + 1),
    }

    sim_rows = [
        ("Current Baseline", res["prob"] * 100, PAN_NAVY),
        ("+ Promotion & Level Up", _predict_employee(scen_promo)["prob"] * 100, "#457B9D"),
        ("+ Remove Overtime & Boost WLB", _predict_employee(scen_ot)["prob"] * 100, "#F4A261"),
        ("+ Upskilling & Engagement", _predict_employee(scen_ld)["prob"] * 100, "#7C3AED"),
        ("Combined Retention Package", _predict_employee(scen_all)["prob"] * 100, "#00A878"),
    ]
    sim_df = pd.DataFrame(sim_rows, columns=["Scenario", "Attrition Risk (%)", "Color"])

    fig_sim = go.Figure(
        go.Bar(
            y=sim_df["Scenario"],
            x=sim_df["Attrition Risk (%)"],
            orientation="h",
            marker_color=sim_df["Color"],
            text=sim_df["Attrition Risk (%)"].map("{:.1f}%".format),
            textposition="outside",
        )
    )
    fig_sim.update_layout(
        xaxis_title="Predicted Attrition Probability (%)",
        yaxis_title="",
        yaxis_autorange="reversed",
        xaxis_range=[0, max(35.0, sim_df["Attrition Risk (%)"].max() * 1.2)],
        showlegend=False,
    )
    fmt_fig(fig_sim, height=310, title="Simulated Attrition Risk Reduction Across HR Interventions")
    st.plotly_chart(fig_sim, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: MODEL PERFORMANCE & FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_perf:
    section("Random Forest Evaluation Metrics (Stratified 80/20 + 5-Fold CV)", icon_name="target")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Test Accuracy", f"{metrics.get('accuracy', 0.833) * 100:.1f}%")
    k2.metric("Test ROC-AUC", f"{metrics.get('roc_auc', 0.773):.3f}")
    k3.metric("5-Fold CV AUC", f"{metrics.get('cv_auc_mean', 0.798):.3f}")
    k4.metric("Precision (Leave)", f"{metrics.get('precision', 0.455):.3f}")
    k5.metric("Recall (Leave)", f"{metrics.get('recall', 0.213):.3f}")

    divider()

    col_cm, col_roc = st.columns(2)

    with col_cm:
        cm = metrics.get("confusion_matrix", [[235, 12], [37, 10]])
        fig_cm = go.Figure(
            go.Heatmap(
                z=cm,
                x=["Predicted Stay", "Predicted Leave"],
                y=["Actual Stay", "Actual Leave"],
                colorscale=[[0, "#EEF2FA"], [1, PAN_NAVY]],
                text=cm,
                texttemplate="<b>%{text}</b>",
                textfont_size=16,
                showscale=False,
            )
        )
        fig_cm.update_layout(yaxis_autorange="reversed")
        fmt_fig(fig_cm, height=340, title="Confusion Matrix (Test Set · n=294)")
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_roc:
        fpr = metrics.get("fpr", [0.0, 1.0])
        tpr = metrics.get("tpr", [0.0, 1.0])
        auc_val = metrics.get("roc_auc", 0.773)
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"Random Forest (AUC = {auc_val:.3f})",
                line=dict(color=PAN_ORANGE, width=3),
                fill="tozeroy",
                fillcolor="rgba(250,70,22,0.10)",
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(color="#94A3B8", dash="dash", width=1.5),
            )
        )
        fig_roc.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            legend=dict(x=0.45, y=0.08),
        )
        fmt_fig(fig_roc, height=340, title="ROC Curve — Attrition Classifier")
        st.plotly_chart(fig_roc, use_container_width=True)

    divider()

    section("Top 15 Attrition Predictors (Feature Importance)", icon_name="promotion")
    engineered_set = {
        "promotion_gap_ratio",
        "role_stagnation_index",
        "training_intensity_score",
        "manager_stability",
    }
    fi_df = pd.DataFrame(
        {"Feature": rf_features, "Importance": rf_model.feature_importances_}
    ).sort_values("Importance", ascending=False).head(15)
    fi_df["Type"] = fi_df["Feature"].apply(
        lambda x: "Engineered Career Metric" if x in engineered_set else "HR Core Attribute"
    )

    fig_fi = px.bar(
        fi_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Type",
        color_discrete_map={"Engineered Career Metric": PAN_ORANGE, "HR Core Attribute": PAN_NAVY},
        text=fi_df["Importance"].map("{:.3f}".format),
    )
    fig_fi.update_traces(textposition="outside")
    fig_fi.update_layout(
        yaxis_title="",
        xaxis_title="Random Forest Gini Importance",
        yaxis_autorange="reversed",
        xaxis_range=[0, max(0.05, fi_df["Importance"].max() * 1.18)],
        legend=dict(orientation="h", y=1.08),
    )
    fmt_fig(fig_fi, height=480, title="Top 15 Drivers of Employee Attrition")
    st.plotly_chart(fig_fi, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: HIGH-RISK RETAINED WORKFORCE WATCHLIST
# ═══════════════════════════════════════════════════════════════════════════════
with tab_watch:
    section("ML Risk Tier Breakdown (Active Filter Cohort)", icon_name="risk")

    if "attrition_risk_category" in fdf.columns and "attrition_risk_score" in fdf.columns:
        wc1, wc2 = st.columns([1, 1.5])
        with wc1:
            rc = (
                fdf["attrition_risk_category"]
                .value_counts()
                .reindex(["High Risk", "Medium Risk", "Low Risk"], fill_value=0)
                .reset_index()
            )
            rc.columns = ["Risk Tier", "Count"]
            fig_rc = px.pie(
                rc,
                names="Risk Tier",
                values="Count",
                hole=0.58,
                color="Risk Tier",
                color_discrete_map=RISK_PALETTE,
            )
            fig_rc.update_traces(textposition="outside", textinfo="percent+label")
            fmt_fig(fig_rc, height=340, title="Predicted ML Attrition Risk Tiers")
            st.plotly_chart(fig_rc, use_container_width=True)

        with wc2:
            fig_quad = px.scatter(
                fdf,
                x="promotion_gap_ratio",
                y="attrition_risk_score",
                color="Attrition",
                color_discrete_map={"Yes": "#E63946", "No": "#00A878"},
                hover_data=["Department", "JobRole", "cluster_label", "MonthlyIncome"],
                opacity=0.68,
            )
            fig_quad.add_hline(y=0.60, line_dash="dash", line_color="#E63946", annotation_text="ML High Risk (60%)")
            fig_quad.add_vline(x=0.50, line_dash="dash", line_color=PAN_NAVY, annotation_text="High Promo Gap (0.50)")
            fig_quad.update_layout(
                xaxis_title="Promotion Gap Ratio",
                yaxis_title="Predicted Attrition Probability",
            )
            fmt_fig(fig_quad, height=340, title="Double-Risk Matrix: Promotion Gap vs. ML Attrition Risk")
            st.plotly_chart(fig_quad, use_container_width=True)

        divider()
        section("Retained Employees Flagged High/Medium Risk by Random Forest", icon_name="retention")

        watch_df = fdf[(fdf["Attrition"] == "No") & (fdf["attrition_risk_score"] >= 0.30)].copy()
        if len(watch_df) > 0:
            show_cols = [
                "EmployeeNumber",
                "Department",
                "JobRole",
                "JobLevel",
                "OverTime",
                "YearsAtCompany",
                "YearsSinceLastPromotion",
                "promotion_gap_score",
                "cluster_label",
                "attrition_risk_score",
                "attrition_risk_category",
            ]
            show_cols = [c for c in show_cols if c in watch_df.columns]
            watch_sorted = watch_df[show_cols].sort_values("attrition_risk_score", ascending=False).reset_index(drop=True)

            st.dataframe(
                watch_sorted.style.background_gradient(subset=["attrition_risk_score"], cmap="YlOrRd").format(
                    {"attrition_risk_score": "{:.1%}"}
                ),
                use_container_width=True,
                height=420,
            )
            st.caption(
                f"Showing {len(watch_sorted):,} currently retained employees with >= 30% predicted attrition probability."
            )
            cdl, _ = st.columns([1.6, 4])
            with cdl:
                download_csv(watch_sorted, "ml_attrition_watchlist.csv", "Export ML Watchlist CSV")
        else:
            st.info("No currently retained employees with >= 30% ML risk in the active filter slice.")
    else:
        st.info("ML risk score columns are missing. Re-run `python run_pipeline.py` to generate them.")
