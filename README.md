# ChurnGuard

**A production-style customer churn prediction platform: model training with experiment tracking, a REST prediction API, an explainable web app, and automated data and model drift monitoring.**

![CI](https://github.com/swathimol/churnguard/actions/workflows/ci.yml/badge.svg)

> **Live demo:** _add your Streamlit link here_ &nbsp;|&nbsp; **API docs:** _add your Render URL_/docs

---

## What it does

Telecom companies lose revenue when customers cancel. ChurnGuard predicts **who is likely to churn**, explains **why**, and **watches itself** after deployment so the model doesn't silently decay.

- **Predicts** churn probability for a customer (calibrated XGBoost model).
- **Explains** every prediction with its top 3 drivers (per-feature contributions).
- **Monitors** live traffic against the training data: feature drift (PSI and KS test), prediction drift and, once true labels arrive, live model performance.
- **Tracks and versions** every training run in MLflow, with a champion/challenger gate so a worse model can't replace the current one.
- **Ships** as Docker containers with CI/CD and a scheduled drift check.

## Architecture

```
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
```

## Tech stack

| Area | Tools |
|---|---|
| Modelling | Python, pandas, scikit-learn, XGBoost, isotonic calibration |
| Experiment tracking and registry | MLflow |
| Serving | FastAPI, Pydantic, Uvicorn |
| Web app | Streamlit |
| Monitoring | PSI, KS test, prediction and performance drift |
| Packaging and CI/CD | Docker, docker-compose, GitHub Actions, pytest |
| Hosting | Render (API), Streamlit Community Cloud (UI); Cloud Run workflow included |

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (about 7,000 customers, 21 columns, about 26% churn). Original source: [IBM sample data](https://github.com/IBM/telco-customer-churn-on-icp4d).
Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` into `data/raw/` (it is not stored in this repo).

## Model results

Held-out test set (15% stratified split). Replace the values below with your MLflow output.

| Metric | Value |
|---|---|
| ROC-AUC | _fill in_ |
| PR-AUC | _fill in_ |
| Precision / Recall at chosen threshold | _fill in_ |
| Decision threshold | _fill in_ (chosen from retention-offer cost vs saved-customer value) |

Design choices: class weights instead of resampling, probability calibration so scores can drive business thresholds, and a cost-based decision threshold. Costs used: _state your assumed value saved and offer cost_.

## Quickstart

The API, web app and training each use their own virtual environment, because their dependency pins conflict.

```bash
# 1. API
python -m venv .venv && .venv\Scripts\activate          # Windows (use source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt pytest httpx
pytest -q
uvicorn app.api:app --port 8080                          # docs at http://localhost:8080/docs

# 2. Web app (new terminal)
python -m venv .venv-ui && .venv-ui\Scripts\activate
pip install -r ui/requirements.txt
set API_URL=http://localhost:8080
streamlit run ui/app.py                                  # http://localhost:8501

# 3. Or everything in containers
docker compose up --build
```

### Retrain and track a model

```bash
python -m venv .venv-train && .venv-train\Scripts\activate
pip install -r requirements-train.txt
python -m training.train --data data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
mlflow ui --backend-store-uri sqlite:///mlflow.db        # http://localhost:5000
python -m training.export_champion                       # copy the champion into artifacts/
```

### Demo the drift detection

```bash
python scripts/simulate_traffic.py --n 200 --labels      # normal traffic with true labels
python scripts/simulate_traffic.py --n 500 --drift       # shifted prices and tenure
```
Open the **Monitoring** tab and click **Refresh drift report**.
_Add before/after screenshots here._

## Project structure

```
app/          FastAPI service and shared feature engineering
monitoring/   drift and performance metrics
ui/           Streamlit web app
training/     reproducible training pipeline and champion export (MLflow)
scripts/      traffic simulator for the drift demo
tests/        API smoke tests
artifacts/    champion model bundle shipped in the Docker image
.github/      CI/CD and scheduled drift-monitor workflows
```

## Roadmap

- [x] Model, REST API and explainable web app
- [x] Drift monitoring: data, prediction and performance
- [x] Docker, CI and scheduled drift check
- [x] MLflow tracking, registry and champion/challenger gate
- [ ] Postgres log store, API-key auth, structured logging and `/metrics`
- [ ] Scheduled monitoring job with Slack or email alerts
- [ ] Automated retraining triggered by drift, gated on validation
- [ ] Staging and production environments, canary rollout, Grafana dashboards, DVC

## Known limitations

- Prediction logs are written to the container's local disk (ephemeral). A production setup would use a database or warehouse.
- Drift raises an alert but does not retrain automatically yet.
- The Telco dataset is static, so drift is demonstrated with simulated traffic.
- `--allow-unauthenticated` and open endpoints are for demo use. Add authentication before real use.

## Author

**Swathi** | [GitHub](https://github.com/swathimol)
