"""
tests/test_pipeline_and_models.py
Automated verification tests for raw data integrity, ML pipeline outputs,
serialized model artifacts, utility helpers, and Streamlit page compilation.
"""

import os
import py_compile
import sys

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.icons import brand_logo_svg, svg_icon
from src.utils import CLUSTER_NAMES, safe_mean, safe_pct


def test_raw_dataset_integrity():
    raw_path = os.path.join(BASE_DIR, "data", "raw", "WA_Fn-UseC_-HR-Employee-Attrition.csv")
    assert os.path.exists(raw_path), "Raw CSV file missing"
    df = pd.read_csv(raw_path)
    assert df.shape == (1470, 35)
    assert int(df.isna().sum().sum()) == 0
    assert pd.api.types.is_numeric_dtype(df["JobInvolvement"])


def test_processed_scored_dataset_schema_and_clusters():
    scored_path = os.path.join(BASE_DIR, "data", "processed", "hr_final_scored.csv")
    assert os.path.exists(scored_path), "Processed scored CSV missing"
    df = pd.read_csv(scored_path)
    assert len(df) == 1470

    required_cols = [
        "promotion_gap_ratio",
        "role_stagnation_index",
        "training_intensity_score",
        "manager_stability",
        "cluster",
        "cluster_label",
        "promotion_gap_score",
        "retention_opportunity",
        "training_need",
        "pca_1",
        "pca_2",
        "attrition_risk_score",
        "attrition_risk_category",
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing column: {col}"
        assert int(df[col].isna().sum()) == 0, f"Null values found in {col}"

    assert int(df["retention_opportunity"].sum()) == 172
    assert int(df["training_need"].sum()) == 341

    # Verify centroid-aligned cluster labels
    means = df.groupby("cluster_label")[["YearsAtCompany", "promotion_gap_ratio"]].mean()
    assert means.loc["Early-Career Explorers", "YearsAtCompany"] < 2.0
    assert means.loc["Stable Long-Term Contributors", "YearsAtCompany"] > 15.0
    assert means["promotion_gap_ratio"].idxmax() == "Promotion-Stalled Employees"


def test_serialized_models_load_and_predict():
    src_dir = os.path.join(BASE_DIR, "src")
    scaler = joblib.load(os.path.join(src_dir, "scaler.pkl"))
    pca = joblib.load(os.path.join(src_dir, "pca_model.pkl"))
    kmeans = joblib.load(os.path.join(src_dir, "kmeans_model.pkl"))
    rf = joblib.load(os.path.join(src_dir, "rf_attrition_model.pkl"))
    rf_feats = joblib.load(os.path.join(src_dir, "rf_feature_names.pkl"))
    encoders = joblib.load(os.path.join(src_dir, "rf_encoders.pkl"))
    metrics = joblib.load(os.path.join(src_dir, "rf_metrics.pkl"))

    assert len(rf_feats) == 26
    assert metrics["cv_auc_mean"] > 0.75
    assert set(encoders.keys()) == {"OverTime", "BusinessTravel", "Department", "MaritalStatus"}

    # Test clustering + PCA inference
    sample_clust = np.zeros((1, 9))
    scaled = scaler.transform(sample_clust)
    pca_out = pca.transform(scaled)
    cid = int(kmeans.predict(scaled)[0])
    assert pca_out.shape == (1, 2)
    assert cid in CLUSTER_NAMES

    # Test RF inference
    sample_rf = pd.DataFrame([np.zeros(len(rf_feats))], columns=rf_feats)
    proba = rf.predict_proba(sample_rf)[0, 1]
    assert 0.0 <= proba <= 1.0


def test_utils_and_icons_helpers():
    assert safe_pct(25, 100) == 25.0
    assert safe_pct(10, 0) == 0.0
    assert safe_mean(pd.Series([2.0, 4.0])) == 3.0
    assert safe_mean(pd.Series(dtype=float)) == 0.0

    logo = brand_logo_svg(48)
    assert "<svg" in logo and 'width="48"' in logo
    for key in ["overview", "cluster", "promotion", "retention", "managerial", "ml"]:
        assert "<svg" in svg_icon(key)


def test_all_python_files_compile():
    targets = [
        os.path.join(BASE_DIR, "run_pipeline.py"),
        os.path.join(BASE_DIR, "generate_report.py"),
        os.path.join(BASE_DIR, "src", "icons.py"),
        os.path.join(BASE_DIR, "src", "utils.py"),
        os.path.join(BASE_DIR, "app", "main.py"),
    ]
    pages_dir = os.path.join(BASE_DIR, "app", "pages")
    for fn in sorted(os.listdir(pages_dir)):
        if fn.endswith(".py"):
            targets.append(os.path.join(pages_dir, fn))

    for path in targets:
        py_compile.compile(path, doraise=True)
