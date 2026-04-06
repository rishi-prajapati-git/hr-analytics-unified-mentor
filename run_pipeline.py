"""
run_pipeline.py
End-to-end pipeline runner for HR Analytics project.
Reproduces all processed data outputs from raw CSV → final scored CSV.
"""

import os
import sys
import warnings
import time

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import joblib

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR  = os.path.join(BASE, "data", "raw")
PROC_DIR = os.path.join(BASE, "data", "processed")
SRC_DIR  = os.path.join(BASE, "src")
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(SRC_DIR,  exist_ok=True)

RAW_FILE = os.path.join(RAW_DIR, "WA_Fn-UseC_-HR-Employee-Attrition.csv")

def banner(msg):
    print("\n" + "="*60)
    print(f"  {msg}")
    print("="*60)

# ─────────────────────────────────────────────
# STEP 1: Load raw data
# ─────────────────────────────────────────────
banner("STEP 1 — Loading Raw Data")
if not os.path.exists(RAW_FILE):
    print(f"❌ Raw file not found: {RAW_FILE}")
    sys.exit(1)

df = pd.read_csv(RAW_FILE)
print(f"✅ Loaded | Shape: {df.shape}")
print(f"   Attrition rate: {(df['Attrition']=='Yes').mean()*100:.1f}%")

# ─────────────────────────────────────────────
# STEP 2: Feature Engineering
# ─────────────────────────────────────────────
banner("STEP 2 — Feature Engineering")

# Map attrition
df["Attrition_num"] = df["Attrition"].map({"Yes": 1, "No": 0})

# Promotion gap ratio  = YearsSinceLastPromotion / (YearsAtCompany + 1)
df["promotion_gap_ratio"] = df["YearsSinceLastPromotion"] / (df["YearsAtCompany"] + 1)

# Role stagnation index = YearsInCurrentRole / (YearsAtCompany + 1)
df["role_stagnation_index"] = df["YearsInCurrentRole"] / (df["YearsAtCompany"] + 1)

# Training intensity score = TrainingTimesLastYear / (YearsAtCompany + 1)
df["training_intensity_score"] = df["TrainingTimesLastYear"] / (df["YearsAtCompany"] + 1)

# Manager stability = YearsWithCurrManager / (YearsAtCompany + 1)
df["manager_stability"] = df["YearsWithCurrManager"] / (df["YearsAtCompany"] + 1)

print("✅ Created: promotion_gap_ratio, role_stagnation_index, training_intensity_score, manager_stability")

# Save engineered features
fe_path = os.path.join(PROC_DIR, "hr_features_engineered.csv")
df.to_csv(fe_path, index=False)
print(f"   Saved → {fe_path}")

# ─────────────────────────────────────────────
# STEP 3: Clustering
# ─────────────────────────────────────────────
banner("STEP 3 — K-Means Clustering (K=5)")

FEATURES = [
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

X = df[FEATURES].copy()

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"   Features scaled | Shape: {X_scaled.shape}")

# PCA for archiving (2 components for viz)
pca = PCA(n_components=2, random_state=42)
pca.fit(X_scaled)

# K-Means
OPTIMAL_K = 5
km = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
df["cluster"] = km.fit_predict(X_scaled)

dist = df["cluster"].value_counts().sort_index()
print(f"✅ Cluster distribution:\n{dist.to_string()}")

# Save models
joblib.dump(scaler, os.path.join(SRC_DIR, "scaler.pkl"))
joblib.dump(pca,    os.path.join(SRC_DIR, "pca_model.pkl"))
joblib.dump(km,     os.path.join(SRC_DIR, "kmeans_model.pkl"))
print("   Models saved → src/")

# Save clustered data
cl_path = os.path.join(PROC_DIR, "hr_clustered.csv")
df.to_csv(cl_path, index=False)
print(f"   Saved → {cl_path}")

# ─────────────────────────────────────────────
# STEP 4: Scoring & Labeling
# ─────────────────────────────────────────────
banner("STEP 4 — Scoring & Labeling")

# Cluster names
CLUSTER_NAMES = {
    0: "Fast-Track Performers",
    1: "Stable Long-Term Contributors",
    2: "Promotion-Stalled Employees",
    3: "Early-Career Explorers",
    4: "High-Risk Stagnation Profiles",
}
df["cluster_label"] = df["cluster"].map(CLUSTER_NAMES)
print(f"✅ Cluster labels applied:")
print(df["cluster_label"].value_counts().to_string())

# Promotion gap score
conditions = [
    (df["promotion_gap_ratio"] >= 0.5) & (df["role_stagnation_index"] >= 0.5),
    (df["promotion_gap_ratio"] >= 0.3) | (df["role_stagnation_index"] >= 0.3),
]
df["promotion_gap_score"] = np.select(conditions, ["High", "Medium"], default="Low")
print(f"\n✅ Promotion gap scores:")
print(df["promotion_gap_score"].value_counts().to_string())

# Retention opportunity flag
df["retention_opportunity"] = (
    (df["Attrition"] == "No")
    & (df["JobSatisfaction"] >= 2)
    & (df["promotion_gap_score"] == "High")
).astype(int)

# Training need flag
q25 = df["training_intensity_score"].quantile(0.25)
df["training_need"] = (
    (df["training_intensity_score"] < q25)
    & (df["YearsAtCompany"] > 3)
).astype(int)

print(f"\n✅ Retention opportunities: {df['retention_opportunity'].sum()}")
print(f"   Employees needing training: {df['training_need'].sum()}")

# Save final scored dataset
final_path = os.path.join(PROC_DIR, "hr_final_scored.csv")
df.to_csv(final_path, index=False)
print(f"\n✅ Final dataset saved → {final_path}")
print(f"   Shape: {df.shape} | Columns: {df.shape[1]}")

# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────
banner("PIPELINE COMPLETE ✅")
print(f"  Raw records    : {len(df):,}")
print(f"  Features built : 4 (promotion_gap_ratio, role_stagnation_index,")
print(f"                       training_intensity_score, manager_stability)")
print(f"  Clusters       : {OPTIMAL_K}")
print(f"  Attrition rate : {(df['Attrition']=='Yes').mean()*100:.1f}%")
print(f"  High-risk emps : {(df['promotion_gap_score']=='High').sum()}")
print(f"  Retention opps : {df['retention_opportunity'].sum()}")
print("\n  Output files:")
print(f"    data/processed/hr_features_engineered.csv")
print(f"    data/processed/hr_clustered.csv")
print(f"    data/processed/hr_final_scored.csv")
print(f"    src/scaler.pkl | pca_model.pkl | kmeans_model.pkl")
print("\n  --> Run: python -m streamlit run app/main.py")
