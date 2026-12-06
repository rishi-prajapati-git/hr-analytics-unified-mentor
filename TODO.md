# Project Roadmap & TODO — HR Analytics (PAN · Unified Mentor)

## Completed (v1.0 -> v2.0)

- [x] **Repository Hygiene & Recovery**
  - Restored accidentally relocated `app/` directory back to project root
  - Added `.gitignore` and removed `.ipynb_checkpoints/`, `__pycache__/`, and temp artifacts
  - Fixed corrupted numeric value (`JobInvolvement`) in raw IBM HR CSV
- [x] **Brand Identity & Sidebar Features**
  - Designed custom vector & raster logos (`assets/pan_hr_logo.svg`, `pan_hr_logo.png`, `favicon.png`)
  - Built inline SVG icon library (`src/icons.py`) for navigation, filters, ML status, and KPI cards
  - Upgraded `src/utils.py` with `st.logo()`, Overtime & Attrition filters, Reset Filters, Live Cohort Pulse, Active ML Engine card, and filtered CSV export
- [x] **Unified 5-Stage ML Pipeline (`run_pipeline.py`)**
  - Integrated Feature Engineering, StandardScaler + PCA (2D), K-Means (`K=5`), Promotion Gap Scoring, and Random Forest Attrition Classifier into one command
  - Fixed cluster label mapping to match true K-Means centroids
- [x] **Multi-Page Dashboard Upgrades**
  - Added Problem Statement & ML Pipeline tab + Retention ROI Simulator to `app/main.py`
  - Added PCA 2D projection and centroid-verified business definitions to `1_Cluster_Analysis.py`
  - Added empty-filter safety guards and ML risk columns across Pages 2, 3, and 4
  - Built complete `5_ML_Prediction.py` (Live Attrition Predictor, What-If Intervention Simulator, ROC/CM Diagnostics, Feature Importance, and Watchlist)
- [x] **Testing & Documentation**
  - Added `tests/test_pipeline_and_models.py` covering data integrity, pipeline outputs, models, and compilation
  - Updated `requirements.txt`, `generate_report.py`, and `README.md`

---

## Future Enhancements (v2.1+)

- [ ] **Model Explainability (SHAP)**: Add per-employee SHAP force/waterfall plots on `5_ML_Prediction.py` to explain individual attrition drivers
- [ ] **Model Benchmarking**: Compare Random Forest against XGBoost, LightGBM, and Logistic Regression with threshold tuning for higher Recall
- [ ] **Automated CI Pipeline**: Add `.github/workflows/ci.yml` to run `pytest` and `run_pipeline.py` validation on every push
- [ ] **Containerization**: Add `Dockerfile` and `docker-compose.yml` for one-click cloud deployment (Streamlit Community Cloud / Render)
- [ ] **HRIS Data Connector**: Support uploading custom company HR CSVs via `st.file_uploader` with automatic schema validation
