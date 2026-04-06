# 🔒 Career Progression & Promotion Gap Analysis
### Retention Optimization Dashboard · Palo Alto Networks · Unified Mentor Internship · 2026

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.18+-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white)

**A production-grade HR Analytics dashboard that identifies career stagnation patterns and retention opportunities using unsupervised machine learning.**

[🚀 Live Dashboard](#-how-to-run) · [📊 Key Findings](#-key-findings) · [🏗️ Architecture](#-architecture) · [📖 Research Paper](#-research-paper)

</div>

---

## 📌 Project Overview

Traditional attrition prediction models answer **"WHO might leave."**  
This project answers **"WHY employees eventually disengage"** — by uncovering promotion gaps and career stagnation patterns before disengagement occurs.

> **Business Value:** We identified **172 high-priority retention opportunities** among 1,470 employees — employees who are currently retained, still engaged, but structurally stagnant. Proactive intervention on this cohort can prevent significant turnover costs.

---

## 🎯 Problem Statement

Palo Alto Networks lacked:

| Gap | Business Impact |
|-----|----------------|
| No data-driven view of career progression | Promotions given reactively, not strategically |
| No identification of promotion-stalled employees | High-value employees leave unnoticed |
| No early signals before disengagement | HR acts only after resignation — too late |
| Generic retention strategies | One-size-fits-all approach is ineffective |

---

## 📊 Key Findings

| Metric | Value | Insight |
|--------|-------|---------|
| **Total Employees Analysed** | 1,470 | Full workforce dataset |
| **Overall Attrition Rate** | 16.1% (237 employees) | 1 in 6 employees left |
| **High Stagnation Risk** | 259 employees (17.6%) | Immediate HR attention needed |
| **Retention Opportunities** | **172 employees** | Can still be saved — act now |
| **Employees Needing Training** | 341 | Structured upskilling required |
| **Highest Attrition Cluster** | Stable Long-Term (33.2%) | Long tenure ≠ loyalty without growth |
| **Highest Risk Department** | Sales (20.6%) | Priority department for HR |
| **Avg Promotion Gap** | 2.2 years | Across all employees |

---

## 🏗️ Architecture

```
hr-analytics-pan/
│
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-HR-Employee-Attrition.csv   # IBM HR dataset (1,470 records)
│   └── processed/
│       ├── hr_features_engineered.csv               # +4 derived metrics
│       ├── hr_clustered.csv                         # +cluster assignments
│       └── hr_final_scored.csv                      # +gap scores + retention flags
│
├── notebooks/
│   ├── 01_EDA.ipynb                                 # Exploratory Data Analysis (9 charts)
│   ├── 02_feature_engineering.ipynb                 # 4 custom career health metrics
│   ├── 03_clustering.ipynb                          # K-Means + Hierarchical validation
│   └── 04_scoring_labeling.ipynb                    # Gap scoring + retention flags
│
├── app/
│   ├── main.py                                      # Executive Overview (Home)
│   └── pages/
│       ├── 1_Cluster_Analysis.py                    # K-Means deep dive
│       ├── 2_Promotion_Gap_Monitor.py               # Stagnation analysis
│       ├── 3_Retention_Panel.py                     # At-risk employees + actions
│       └── 4_Managerial_Insights.py                 # Leadership & org analysis
│
├── src/
│   ├── utils.py                                     # Shared design system + utilities
│   ├── kmeans_model.pkl                             # Serialised K-Means (K=5)
│   ├── scaler.pkl                                   # Fitted StandardScaler
│   └── pca_model.pkl                                # Fitted PCA (2 components)
│
├── reports/
│   └── figures/                                     # 16 saved EDA + ML charts
│
├── run_pipeline.py                                  # One-command end-to-end pipeline
├── requirements.txt                                 # Pinned dependencies
└── README.md
```

---

## 🔬 Methodology

### Step 1 — Exploratory Data Analysis
Analysed the raw dataset across 9 key visualisations covering attrition distribution, age demographics, department-level patterns, overtime impact, and promotion gap distribution.

**Key EDA Insight:** A significant number of employees had not received a promotion for 5–10+ years, confirming promotion stagnation as a systemic problem.

### Step 2 — Feature Engineering
Created 4 derived career health metrics from existing columns:

| Feature | Formula | Interpretation |
|---------|---------|----------------|
| `promotion_gap_ratio` | `YearsSinceLastPromotion / (YearsAtCompany + 1)` | Proportion of tenure spent without promotion |
| `role_stagnation_index` | `YearsInCurrentRole / (YearsAtCompany + 1)` | Proportion of tenure in the same designation |
| `training_intensity_score` | `TrainingTimesLastYear / (YearsAtCompany + 1)` | Training investment relative to tenure |
| `manager_stability` | `YearsWithCurrManager / (YearsAtCompany + 1)` | Career support continuity |

> `+1` added to all denominators to prevent division-by-zero for new employees.

### Step 3 — Preprocessing
- Applied `StandardScaler` to normalise all 9 clustering features to zero mean and unit variance
- Ensures no single feature dominates due to numeric range differences

### Step 4 — K-Means Clustering
- **Algorithm:** K-Means (`sklearn.cluster.KMeans`)
- **Optimal K:** 5 — validated by three independent methods:
  - ✅ Elbow Method (inertia curve inflection point)
  - ✅ Silhouette Score (highest average coefficient at K=5)
  - ✅ Hierarchical Clustering / Dendrogram (Ward linkage on 200-sample subset)

### Step 5 — Cluster Labeling

| Cluster | Size | Attrition | Profile |
|---------|------|-----------|---------|
| Fast-Track Performers | 645 (43.9%) | 11.2% | Low gap, strong progression — company stars |
| Early-Career Explorers | 276 (18.8%) | 18.8% | New employees, still calibrating |
| Stable Long-Term Contributors | 214 (14.6%) | **33.2%** | Long tenure, minimal growth — critical risk |
| High-Risk Stagnation Profiles | 186 (12.7%) | 14.5% | High stagnation + low training |
| Promotion-Stalled Employees | 149 (10.1%) | 10.1% | Promotion specifically delayed |

### Step 6 — Promotion Gap Scoring

```python
# High: both metrics above 0.5
# Medium: either metric above 0.3
# Low: neither condition met
conditions = [
    (df['promotion_gap_ratio'] >= 0.5) & (df['role_stagnation_index'] >= 0.5),
    (df['promotion_gap_ratio'] >= 0.3) | (df['role_stagnation_index'] >= 0.3),
]
df['promotion_gap_score'] = np.select(conditions, ['High', 'Medium'], default='Low')
```

### Step 7 — Retention Opportunity Identification

```python
# Employees who: are still retained + still engaged + career-stagnant
df['retention_opportunity'] = (
    (df['Attrition'] == 'No') &           # Still at company
    (df['JobSatisfaction'] >= 2) &         # Still engaged
    (df['promotion_gap_score'] == 'High')  # But career stagnant
).astype(int)
# Result: 172 employees identified
```

---

## 💻 Tech Stack

| Technology | Version | Purpose |
|-----------|---------|---------|
| Python | 3.10+ | Core language |
| pandas | ≥ 2.0 | Data manipulation |
| numpy | ≥ 1.24 | Numerical operations |
| scikit-learn | ≥ 1.3 | ML pipeline (KMeans, StandardScaler, PCA) |
| scipy | latest | Hierarchical clustering, Dendrogram |
| plotly | ≥ 5.18 | Interactive dashboard charts |
| streamlit | ≥ 1.32 | Multi-page web application |
| joblib | ≥ 1.3 | Model serialisation (.pkl) |
| statsmodels | ≥ 0.14 | OLS regression trendlines |
| matplotlib + seaborn | latest | Static EDA charts |

---

## 🚀 How to Run

### Prerequisites
```bash
pip install -r requirements.txt
```

### Step 1 — Generate All Processed Data
```bash
python run_pipeline.py
```
This single command executes the complete ML pipeline in ~15 seconds:
- Loads raw CSV
- Engineers 4 career health features
- Fits K-Means (K=5), StandardScaler, PCA
- Scores all employees (High/Medium/Low)
- Flags 172 retention opportunities
- Saves 3 CSV files + 3 model files

### Step 2 — Launch the Dashboard
```bash
python -m streamlit run app/main.py --server.port 8501
```

### Step 3 — Open in Browser
```
http://localhost:8501
```

---

## 📱 Dashboard Pages

| Page | URL | What It Shows |
|------|-----|---------------|
| Executive Overview | `/` | 10 KPIs, attrition donuts, cluster sunburst, risk scorecard |
| Cluster Analysis | `/Cluster_Analysis` | Radar chart, box plots, 2D scatter, cluster definitions |
| Promotion Gap Monitor | `/Promotion_Gap_Monitor` | Heatmaps, violin plots, high-risk employee register |
| Retention Panel | `/Retention_Panel` | Funnel chart, priority matrix, suggested actions |
| Managerial Insights | `/Managerial_Insights` | Manager stability, income equity, correlation heatmap |

---

## 📈 KPIs Tracked

The dashboard tracks **30+ KPIs** across 5 pages including:
- Attrition rate & count by department and cluster
- Promotion gap ratio & role stagnation index distribution
- Retention opportunity count and priority score
- Manager stability by cluster and department
- Income equity analysis across job levels
- Training need distribution across departments
- Work-life balance and satisfaction correlation

---

## 📂 Dataset

**Source:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

| Property | Value |
|----------|-------|
| Records | 1,470 employees |
| Features | 35 columns |
| Missing Values | 0 |
| Attrition Rate | 16.1% |
| Departments | 3 (Human Resources, Research & Development, Sales) |
| Job Roles | 9 unique roles |

---

## 🎯 Business Recommendations

Based on project findings, we recommend the following HR interventions:

1. **Immediate Promotion Reviews** — For the 259 High-gap employees, initiate structured promotion review cycles within 30 days
2. **Targeted Training Programs** — Enroll 341 employees identified as training-deficient in structured upskilling programs
3. **Role Rotation Policy** — Introduce a mandatory role-change review for employees with 4+ years in the same designation
4. **Manager Continuity Program** — Reduce manager turnover for employees flagged with low manager stability scores
5. **Sales Department Priority** — Launch a dedicated retention programme for Sales, which has the highest attrition rate at 20.6%

---

## 👨‍💻 Author

**Rishi Prajapati**  
Data Science Intern · Unified Mentor  
Organisation: Palo Alto Networks  
Year: 2026

---

## 📄 License

This project was developed as part of the Unified Mentor Data Science Internship Programme.  
Dataset: IBM HR Analytics (Public Domain — Kaggle).

---

<div align="center">
<sub>Career Progression & Promotion Gap Analysis · Palo Alto Networks · Unified Mentor · Rishi Prajapati · 2026</sub>
</div>
