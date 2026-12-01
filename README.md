# ChurnGuard-A-production-style-customer-churn-prediction-platform
ChurnGuard  A production-style customer churn prediction platform: model training with experiment tracking, a REST prediction API, an explainable web app, and automated data and model drift monitoring.
What it does

Telecom companies lose revenue when customers cancel. ChurnGuard predicts who is likely to churn, explains why, and watches itself after deployment so the model doesn't silently decay.

Predicts churn probability for a customer (calibrated XGBoost model).
Explains every prediction with its top 3 drivers (per-feature contributions).
Monitors live traffic against the training data: feature drift (PSI and KS test), prediction drift and, once true labels arrive, live model performance.
Tracks and versions every training run in MLflow, with a champion/challenger gate so a worse model can't replace the current one.
Ships as Docker containers with CI/CD and a scheduled drift check.
Architecture
                    ┌────────────────────┐
  Streamlit UI ───► │  FastAPI service   │ ──► preprocessor ► XGBoost ► calibrator
 (Predict / Monitor)│ /predict /feedback │            │
                    │ /drift   /health   │            └─► probability + top reasons
                    └─────────┬──────────┘
                              │ logs every request
                              ▼
                    prediction + feedback logs ──► drift engine (PSI, KS, performance)

  Training:  data ► training/train.py ► MLflow (runs, metrics, registry)
                                         └─► champion/challenger gate ► artifacts/ ► Docker image

  CI/CD:     GitHub Actions: test ► build ► deploy      |  cron: drift check every 6h
Tech stack
Area	Tools
Modelling	Python, pandas, scikit-learn, XGBoost, isotonic calibration
Experiment tracking and registry	MLflow
Serving	FastAPI, Pydantic, Uvicorn
Web app	Streamlit
Monitoring	PSI, KS test, prediction and performance drift
Packaging and CI/CD	Docker, docker-compose, GitHub Actions, pytest
Hosting	Render (API), Streamlit Community Cloud (UI); Cloud Run workflow included
Dataset

Telco Customer Churn (about 7,000 customers, 21 columns, about 26% churn). Original source: IBM sample data. Download WA_Fn-UseC_-Telco-Customer-Churn.csv into data/raw/ (it is not stored in this repo).

Model results

Held-out test set (15% stratified split). Replace the values below with your MLflow output.

Metric	Value
ROC-AUC	fill in
PR-AUC	fill in
Precision / Recall at chosen threshold	fill in
Decision threshold	fill in (chosen from retention-offer cost vs saved-customer value)

Design choices: class weights instead of resampling, probability calibration so scores can drive business thresholds, and a cost-based decision threshold. Costs used: state your assumed value saved and offer cost.
