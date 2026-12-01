# Churn Prediction: deployment + monitoring

```
 Streamlit UI ──► FastAPI /predict ──► preprocessor ► XGBoost ► calibrator ► probability + top reasons
      │                 │  logs every request (logs/predictions.jsonl)
      │                 ├─ /feedback  (true labels arrive later)
      └─ Monitoring ◄── /drift  ◄── PSI + KS vs training data · prediction drift · live performance
 GitHub Actions: test ► build ► deploy (Cloud Run)  +  cron drift check every 6h (fails = alert)
```

## 0. Export from the Colab notebook (run once)
```python
# (a) your artifacts folder already has model/preprocessor/calibrator/config/reference_data
# (b) labelled holdout used to simulate traffic + feedback:
pd.concat([X_test, y_test], axis=1).to_csv("artifacts/holdout_labeled.csv", index=False)
# (c) download:
!zip -r artifacts.zip artifacts
from google.colab import files; files.download("artifacts.zip")
```
Unzip into this project so `artifacts/` holds 6 files. Then pin library versions in `requirements.txt`
(see the comment at the top of that file); a version mismatch is the #1 cause of joblib load errors.

## 1. Run locally
```bash
pip install -r requirements.txt pytest httpx streamlit requests
pytest -q                                           # smoke tests
uvicorn app.api:app --port 8080                     # API docs: http://localhost:8080/docs
API_URL=http://localhost:8080 streamlit run ui/app.py   # web app
# or everything in containers:
docker compose up --build                           # API :8080, UI :8501
```

## 2. See drift detection work
```bash
python scripts/simulate_traffic.py --n 200 --labels   # normal traffic + true labels
# open UI > Monitoring > Refresh: green, performance metrics appear
python scripts/simulate_traffic.py --n 300 --drift    # shifted prices / newer customers
# Refresh again: data drift DETECTED, prediction drift rises
```

## 3. Deploy to the cloud (Google Cloud Run, Mumbai region)
```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

gcloud run deploy churn-api --source . --region asia-south1 \
  --allow-unauthenticated --max-instances 1 --memory 1Gi

API_URL=$(gcloud run services describe churn-api --region asia-south1 --format='value(status.url)')
gcloud run deploy churn-ui --source ui --region asia-south1 \
  --allow-unauthenticated --set-env-vars API_URL=$API_URL
```
Cloud Run needs a billing account, but this traffic level stays inside the free tier.
Free alternatives: Render or Hugging Face Spaces (Docker), using the same Dockerfiles.

## 4. CI/CD and scheduled monitoring
Push to GitHub, then add secrets `GCP_SA_KEY` (service-account JSON with Cloud Run Admin,
Cloud Build Editor, Service Account User, Storage Admin) and `API_URL`.
- `ci.yml`: tests, docker build, auto-deploy on every push to main.
- `drift-monitor.yml`: every 6 hours calls `/drift`; a failed run = drift alert by email.

## 5. Known limits (say these in your write-up)
- Logs live on the container disk (ephemeral; `--max-instances 1` keeps the demo consistent).
  Production: write predictions to Postgres / BigQuery / Cloud Storage, and run the drift job on a schedule.
- Artifacts are committed to git for simplicity. Production: MLflow / Vertex AI model registry.
- Drift triggers an alert, not an automatic retrain. Next step: a retraining pipeline gated on
  validation metrics, then a canary or shadow deployment.
- Add auth (API key / IAM) before exposing a real model; `--allow-unauthenticated` is for demos.
