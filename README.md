<div align="center">

<img src="assets/pan_hr_logo.svg" alt="PAN HR Analytics Logo" width="340"/>

# Career Progression & Promotion Gap Analysis
### Retention Optimization & Attrition AI Dashboard · Palo Alto Networks · Unified Mentor Internship · 2026

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.18+-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)

**A production-grade HR Analytics platform combining Unsupervised Career Segmentation (K-Means + PCA) and Supervised Attrition Prediction (Random Forest) to identify promotion stagnation and actionable retention opportunities.**

[How to Run](#-how-to-run) · [Key Findings](#-key-findings) · [Architecture](#-architecture) · [Dashboard Pages](#-dashboard-pages) · [Roadmap](TODO.md)

</div>

---

## Project Overview

Traditional attrition models answer only **"WHO might leave."**  
This platform answers **"WHY employees eventually disengage"** — uncovering promotion delays, role immobility, manager instability, and training gaps **before** resignation occurs, paired with a live **Random Forest Attrition & What-If Simulator**.

> **Business Impact:** Among **1,470** employees, the platform flags **259** high-stagnation profiles, pinpoints **172 high-priority retention opportunities** (currently retained, satisfied `>= 2/4`, yet career-stalled), and identifies **174 ML High-Risk** attrition candidates (`prob > 60%`).

---

## Problem Statement

| Organisational Gap | Business Impact |
|--------------------|-----------------|
| No data-driven view of career progression | Promotions granted reactively instead of strategically |
| No detection of promotion-stalled talent | High-value contributors disengage unnoticed |
| Lack of early warning signals pre-attrition | HR intervenes only after resignation letters arrive |
| Generic one-size-fits-all retention plans | Wasted L&D spend and unaddressed department hotspots |

---

## Key Findings

| Metric | Value | Insight |
|--------|-------|---------|
| **Total Employees Analysed** | 1,470 | IBM HR Workforce Dataset (0 missing values) |
| **Overall Attrition Rate** | 16.1% (237) | 1 in 6 employees exited |
| **High Stagnation Risk** | 259 (17.6%) | Both promotion gap & role stagnation `>= 0.50` |
| **Retention Opportunities** | **172** | Retained & satisfied (`>= 2/4`), yet promotion-stalled |
| **Employees Needing Training** | 341 | Bottom-quartile training intensity with `> 3 yrs` tenure |
| **ML High Attrition Risk** | 174 | Random Forest predicted attrition probability `> 60%` |
| **Highest-Attrition Cluster** | Early-Career Explorers (33.2%) | New hires (`< 1 yr` tenure) face acute onboarding churn |
| **Highest-Risk Department** | Sales (20.6%) | Primary department for targeted retention sprints |
| **Random Forest 5-Fold CV AUC** | **0.798 ± 0.023** | Test Accuracy `83.3%` · Test ROC-AUC `0.773` |

---

## Architecture

```
hr-analytics-unified-mentor/
│
├── .streamlit/
│   └── config.toml                                  # PAN Navy & Cyber Orange Streamlit theme
│
├── assets/
│   ├── pan_hr_logo.svg                              # Brand shield vector logo
│   ├── pan_hr_logo_compact.svg                      # Compact emblem
│   ├── pan_hr_logo.png                              # Streamlit st.logo() banner
│   └── favicon.png                                  # Browser tab icon
│
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-HR-Employee-Attrition.csv    # IBM HR dataset (1,470 records)
│   └── processed/
│       ├── hr_features_engineered.csv               # +6 derived career health metrics
│       ├── hr_clustered.csv                         # +PCA 2D & K-Means (K=5) clusters
│       └── hr_final_scored.csv                      # +Gap scores, flags & ML risk scores
│
├── notebooks/
│   ├── 01_EDA.ipynb                                 # Exploratory Data Analysis
│   ├── 02_feature_engineering.ipynb                 # Career health ratio engineering
│   ├── 03_clustering.ipynb                          # K-Means, Elbow, Silhouette, Dendrogram
│   ├── 04_scoring_labeling.ipynb                    # Gap scoring & retention flags
│   └── 05_ml_prediction.ipynb                       # Random Forest classifier & CV validation
│
├── app/
│   ├── main.py                                      # Executive Overview, PS & ROI Simulator
│   └── pages/
│       ├── 1_🔵_Cluster_Analysis.py                 # K-Means deep dive & PCA 2D projection
│       ├── 2_📈_Promotion_Gap_Monitor.py            # Dept x Level heatmaps & risk register
│       ├── 3_🛡️_Retention_Panel.py                  # Retention funnel & customizable priority queue
│       ├── 4_👔_Managerial_Insights.py              # Manager stability, pay equity & correlations
│       └── 5_🤖_ML_Prediction.py                    # Live RF predictor, What-If simulator & watchlist
│
├── src/
│   ├── icons.py                                     # Inline SVG logo & sidebar icon library
│   ├── utils.py                                     # Brand theme, st.logo(), sidebar widgets & loaders
│   ├── scaler.pkl                                   # Fitted StandardScaler (9 features)
│   ├── pca_model.pkl                                # Fitted PCA (2 components)
│   ├── kmeans_model.pkl                             # Fitted K-Means (K=5)
│   ├── rf_attrition_model.pkl                       # Trained Random Forest (26 features)
│   ├── rf_feature_names.pkl                         # Ordered RF feature schema
│   ├── rf_encoders.pkl                              # Fitted LabelEncoders for categorical inputs
│   └── rf_metrics.pkl                               # Saved CV/Test evaluation metrics & ROC curve
│
├── reports/
│   └── figures/                                     # Saved static EDA & ML validation charts
│
├── tests/
│   └── test_pipeline_and_models.py                  # Automated pytest verification suite
│
├── run_pipeline.py                                  # One-command 5-stage end-to-end ML pipeline
├── generate_report.py                               # PDF project report generator
├── requirements.txt                                 # Pinned Python dependencies
├── TODO.md                                          # Completed milestones & future roadmap
└── README.md
```

---

## Methodology

### 1. Career Health Feature Engineering
Created derived ratios with `+1` denominator smoothing to prevent division-by-zero for new hires:

| Feature | Formula | Interpretation |
|---------|---------|----------------|
| `promotion_gap_ratio` | `YearsSinceLastPromotion / (YearsAtCompany + 1)` | Fraction of tenure without promotion |
| `role_stagnation_index` | `YearsInCurrentRole / (YearsAtCompany + 1)` | Fraction of tenure in the same role |
| `training_intensity_score` | `TrainingTimesLastYear / (YearsAtCompany + 1)` | Annual upskilling normalized by tenure |
| `manager_stability` | `YearsWithCurrManager / (YearsAtCompany + 1)` | Leadership continuity & sponsorship |
| `income_per_year_tenure` | `MonthlyIncome / (YearsAtCompany + 1)` | Compensation velocity |
| `satisfaction_composite` | Mean of 4 satisfaction/WLB dimensions | Overall employee sentiment index |

### 2. K-Means Workforce Segmentation (`K=5`, Silhouette = `0.2045`)

| Cluster | Size | Attrition | Centroid Profile |
|---------|------|-----------|------------------|
| **Fast-Track Performers** | 645 (43.9%) | 11.2% | Avg tenure 6.3 yrs, very low promo gap (`0.102`) |
| **Promotion-Stalled Employees** | 276 (18.8%) | 18.8% | Avg 4.8 yrs since promo (`gap=0.653`, `stagnation=0.644`) |
| **Early-Career Explorers** | 214 (14.6%) | **33.2%** | New hires (`0.9 yrs` tenure), high onboarding training (`1.813`) |
| **High-Risk Stagnation Profiles** | 186 (12.7%) | 14.5% | 100% top Performance Rating (`4.0`), elevated stagnation (`0.576`) |
| **Stable Long-Term Contributors** | 149 (10.1%) | 10.1% | Senior veterans (`20.0 yrs` tenure, Level `4.0`, `$14,875` avg income) |

### 3. Promotion Gap Scoring & Retention Flags
- **High Risk (`259`):** `promotion_gap_ratio >= 0.5` AND `role_stagnation_index >= 0.5`
- **Medium Risk:** `promotion_gap_ratio >= 0.3` OR `role_stagnation_index >= 0.3`
- **Retention Opportunity (`172`):** `Attrition == "No"` AND `JobSatisfaction >= 2` AND `promotion_gap_score == "High"`

### 4. Supervised Attrition Risk Prediction
Trained a class-balanced `RandomForestClassifier` (`n_estimators=200`, `max_depth=10`) across **26 features** (raw HR metrics + 4 career health ratios + encoded categoricals):
- **5-Fold Stratified CV ROC-AUC:** `0.798 ± 0.023`
- **Test Accuracy:** `83.3%` · **Test ROC-AUC:** `0.773`

---

## Dashboard Pages & Side Features

Every page shares a custom **PAN Navy & Cyber Orange** sidebar featuring the brand SVG shield logo, quick-icon module strip, **6 global workforce filters** (Department, Career Cluster, Promotion Risk, Job Level, Overtime, Attrition Status) with one-click reset, a **Live Cohort Pulse** widget, **Active ML Engine** status card, and **Filtered Cohort CSV Export**.

| Page | Module Highlights |
|------|-------------------|
| **Executive Overview** (`app/main.py`) | 10 KPIs, Donuts, Cluster × Dept Sunburst, Risk Scorecard, **Problem Statement & ML Pipeline** tab, **Retention ROI Savings Simulator** tab |
| **1 · Cluster Analysis** | Expandable cluster KPIs, Radar chart, **PCA 2D Projection**, Box plots, Centroid-verified definitions |
| **2 · Promotion Gap Monitor** | Dept & Role stacked bars, Dept × Level heatmaps, Violin plot, **High-Risk Register** with ML risk % |
| **3 · Retention Panel** | Retention Funnel, ML risk breakdown, Training gap analysis, **Customizable Action Priority Matrix** |
| **4 · Managerial Insights** | Manager continuity ±1σ, Income equity OLS trends, Overtime × WLB curves, Pearson Correlation Heatmap |
| **5 · ML Prediction** | **Live Single-Employee Predictor**, **What-If Intervention Simulator**, ROC/CM Diagnostics, Top 15 Feature Importances, **Retained High-Risk Watchlist** |

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Unified 5-Stage ML Pipeline
```bash
python run_pipeline.py
```

### 3. Launch the Dashboard
```bash
python -m streamlit run app/main.py --server.port 8501
```
Open `http://localhost:8501` in your browser.

### 4. Run Automated Tests
```bash
python -m pytest -v
```

---

## Author & Attribution

**Rishi Prajapati**  
Data Science Intern · Unified Mentor Internship  
Organisation: Palo Alto Networks · 2026  
Dataset: [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (Public Domain)
