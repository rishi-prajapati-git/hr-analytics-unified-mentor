"""
run_pipeline.py
End-to-end 5-stage ML pipeline runner for the HR Analytics project.
Reproduces all processed datasets and serialized ML artifacts from raw CSV:
  1. Raw Data Ingestion & Validation
  2. Career Health Feature Engineering
  3. Unsupervised Workforce Segmentation (StandardScaler, PCA, K-Means K=5)
  4. Promotion Gap Scoring & Retention Opportunity Flagging
  5. Supervised Attrition Risk Prediction (Random Forest + 5-Fold Stratified CV)
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE, "data", "raw")
PROC_DIR = os.path.join(BASE, "data", "processed")
SRC_DIR = os.path.join(BASE, "src")
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(SRC_DIR, exist_ok=True)

RAW_FILE = os.path.join(RAW_DIR, "WA_Fn-UseC_-HR-Employee-Attrition.csv")

# Centroid-verified mapping for KMeans(n_clusters=5, random_state=42, n_init=10)
CLUSTER_NAMES = {
    0: "Fast-Track Performers",          # n=645 | avg tenure 6.3y | promo gap 0.102 | attr 11.2%
    1: "Early-Career Explorers",         # n=214 | avg tenure 0.9y | high onboarding | attr 33.2%
    2: "Stable Long-Term Contributors",  # n=149 | avg tenure 20.0y | senior lvl 4.0 | attr 10.1%
    3: "Promotion-Stalled Employees",    # n=276 | promo gap 0.653 | stagnation 0.644 | attr 18.8%
    4: "High-Risk Stagnation Profiles",  # n=186 | top perf 4.0 | stagnation 0.576 | attr 14.5%
}

CLUSTERING_FEATURES = [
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

RF_NUMERIC_FEATURES = [
    "Age",
    "MonthlyIncome",
    "YearsAtCompany",
    "YearsSinceLastPromotion",
    "YearsInCurrentRole",
    "YearsWithCurrManager",
    "TrainingTimesLastYear",
    "JobSatisfaction",
    "PerformanceRating",
    "WorkLifeBalance",
    "JobLevel",
    "JobInvolvement",
    "EnvironmentSatisfaction",
    "RelationshipSatisfaction",
    "DistanceFromHome",
    "NumCompaniesWorked",
    "TotalWorkingYears",
    "PercentSalaryHike",
    "promotion_gap_ratio",
    "role_stagnation_index",
    "training_intensity_score",
    "manager_stability",
]


def banner(msg: str) -> None:
    print("\n" + "=" * 64)
    print(f"  {msg}")
    print("=" * 64)


def run() -> dict:
    # ─────────────────────────────────────────────
    # STEP 1: Load raw data
    # ─────────────────────────────────────────────
    banner("STEP 1 — Loading & Validating Raw Data")
    if not os.path.exists(RAW_FILE):
        print(f"ERROR: Raw file not found: {RAW_FILE}")
        sys.exit(1)

    df = pd.read_csv(RAW_FILE)
    print(f"Loaded | Shape: {df.shape} | Missing values: {int(df.isna().sum().sum())}")
    print(f"Overall attrition rate: {(df['Attrition'] == 'Yes').mean() * 100:.1f}%")

    # ─────────────────────────────────────────────
    # STEP 2: Feature Engineering
    # ─────────────────────────────────────────────
    banner("STEP 2 — Career Health Feature Engineering")

    df["Attrition_num"] = df["Attrition"].map({"Yes": 1, "No": 0})
    df["promotion_gap_ratio"] = df["YearsSinceLastPromotion"] / (df["YearsAtCompany"] + 1)
    df["role_stagnation_index"] = df["YearsInCurrentRole"] / (df["YearsAtCompany"] + 1)
    df["training_intensity_score"] = df["TrainingTimesLastYear"] / (df["YearsAtCompany"] + 1)
    df["manager_stability"] = df["YearsWithCurrManager"] / (df["YearsAtCompany"] + 1)
    df["income_per_year_tenure"] = df["MonthlyIncome"] / (df["YearsAtCompany"] + 1)
    df["satisfaction_composite"] = (
        df["JobSatisfaction"]
        + df["EnvironmentSatisfaction"]
        + df["RelationshipSatisfaction"]
        + df["WorkLifeBalance"]
    ) / 4.0

    fe_path = os.path.join(PROC_DIR, "hr_features_engineered.csv")
    df.to_csv(fe_path, index=False)
    print(f"Saved engineered features -> {fe_path}")

    # ─────────────────────────────────────────────
    # STEP 3: Unsupervised Clustering (K=5) + PCA
    # ─────────────────────────────────────────────
    banner("STEP 3 — K-Means Clustering (K=5) & PCA Projection")

    X_clust = df[CLUSTERING_FEATURES].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clust)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df["pca_1"] = X_pca[:, 0].round(4)
    df["pca_2"] = X_pca[:, 1].round(4)

    optimal_k = 5
    km = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df["cluster"] = km.fit_predict(X_scaled)
    sil_score = silhouette_score(X_scaled, df["cluster"])

    joblib.dump(scaler, os.path.join(SRC_DIR, "scaler.pkl"))
    joblib.dump(pca, os.path.join(SRC_DIR, "pca_model.pkl"))
    joblib.dump(km, os.path.join(SRC_DIR, "kmeans_model.pkl"))

    cl_path = os.path.join(PROC_DIR, "hr_clustered.csv")
    df.to_csv(cl_path, index=False)
    print(f"Silhouette Score (K=5): {sil_score:.4f}")
    print(f"Cluster distribution:\n{df['cluster'].value_counts().sort_index().to_string()}")

    # ─────────────────────────────────────────────
    # STEP 4: Scoring & Labeling
    # ─────────────────────────────────────────────
    banner("STEP 4 — Cluster Labeling, Gap Scoring & Retention Flags")

    df["cluster_label"] = df["cluster"].map(CLUSTER_NAMES)

    conditions = [
        (df["promotion_gap_ratio"] >= 0.5) & (df["role_stagnation_index"] >= 0.5),
        (df["promotion_gap_ratio"] >= 0.3) | (df["role_stagnation_index"] >= 0.3),
    ]
    df["promotion_gap_score"] = np.select(conditions, ["High", "Medium"], default="Low")

    df["retention_opportunity"] = (
        (df["Attrition"] == "No")
        & (df["JobSatisfaction"] >= 2)
        & (df["promotion_gap_score"] == "High")
    ).astype(int)

    q25 = df["training_intensity_score"].quantile(0.25)
    df["training_need"] = (
        (df["training_intensity_score"] < q25) & (df["YearsAtCompany"] > 3)
    ).astype(int)

    df["action_priority_score"] = (
        df["promotion_gap_ratio"] * 0.40
        + df["role_stagnation_index"] * 0.30
        + ((4 - df["JobSatisfaction"]) / 4.0) * 0.20
        + (1 - df["manager_stability"]) * 0.10
    ).round(4)

    print(f"Retention opportunities: {int(df['retention_opportunity'].sum())}")
    print(f"Training needs flagged : {int(df['training_need'].sum())}")

    # ─────────────────────────────────────────────
    # STEP 5: Supervised Attrition Prediction (Random Forest)
    # ─────────────────────────────────────────────
    banner("STEP 5 — Random Forest Attrition Prediction & Validation")

    encoders = {}
    cat_source_cols = {
        "OverTime_encoded": "OverTime",
        "BusinessTravel_encoded": "BusinessTravel",
        "Department_encoded": "Department",
        "MaritalStatus_encoded": "MaritalStatus",
    }
    for enc_col, raw_col in cat_source_cols.items():
        le = LabelEncoder()
        df[enc_col] = le.fit_transform(df[raw_col])
        encoders[raw_col] = le

    # Keep notebook compatibility while preserving clean string OverTime in main df
    rf_df = df.copy()
    rf_df["OverTime"] = rf_df["OverTime_encoded"]
    rf_feature_names = RF_NUMERIC_FEATURES + [
        "OverTime",
        "BusinessTravel_encoded",
        "Department_encoded",
        "MaritalStatus_encoded",
    ]

    X_rf = rf_df[rf_feature_names]
    y_rf = rf_df["Attrition_num"]

    X_train, X_test, y_train, y_test = train_test_split(
        X_rf, y_rf, test_size=0.2, random_state=42, stratify=y_rf
    )

    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    y_proba = rf_model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(rf_model, X_rf, y_rf, cv=cv, scoring="roc_auc", n_jobs=-1)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "cv_auc_mean": float(cv_auc.mean()),
        "cv_auc_std": float(cv_auc.std()),
        "cv_auc_scores": cv_auc.tolist(),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "silhouette_k5": float(sil_score),
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
    }

    df["attrition_risk_score"] = rf_model.predict_proba(X_rf)[:, 1].round(4)
    df["attrition_risk_category"] = pd.cut(
        df["attrition_risk_score"],
        bins=[-0.001, 0.30, 0.60, 1.001],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )

    # Drop temporary helper column before exporting clean scored dataset
    df = df.drop(columns=["OverTime_encoded"])

    joblib.dump(rf_model, os.path.join(SRC_DIR, "rf_attrition_model.pkl"))
    joblib.dump(rf_feature_names, os.path.join(SRC_DIR, "rf_feature_names.pkl"))
    joblib.dump(encoders, os.path.join(SRC_DIR, "rf_encoders.pkl"))
    joblib.dump(metrics, os.path.join(SRC_DIR, "rf_metrics.pkl"))

    final_path = os.path.join(PROC_DIR, "hr_final_scored.csv")
    df.to_csv(final_path, index=False)

    print(
        f"RF Accuracy: {metrics['accuracy']:.3f} | ROC-AUC: {metrics['roc_auc']:.3f} "
        f"| 5-Fold CV AUC: {metrics['cv_auc_mean']:.3f} +/- {metrics['cv_auc_std']:.3f}"
    )
    print(f"Final scored dataset saved -> {final_path} | Shape: {df.shape}")

    banner("PIPELINE COMPLETE")
    print(f"  Records        : {len(df):,}")
    print(f"  High Promo Gap : {(df['promotion_gap_score'] == 'High').sum():,}")
    print(f"  Retention Opps : {int(df['retention_opportunity'].sum()):,}")
    print(f"  ML High Risk   : {(df['attrition_risk_category'] == 'High Risk').sum():,}")
    print("  --> Launch dashboard: python -m streamlit run app/main.py")

    return metrics


if __name__ == "__main__":
    run()
