import os, tempfile
os.environ["LOG_DIR"] = tempfile.mkdtemp()
from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)
SAMPLE = dict(gender="Female", SeniorCitizen=0, Partner="Yes", Dependents="No", tenure=3,
              PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
              OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
              StreamingTV="No", StreamingMovies="No", Contract="Month-to-month",
              PaperlessBilling="Yes", PaymentMethod="Electronic check",
              MonthlyCharges=80.0, TotalCharges=240.0)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict():
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1 and len(body["top_reasons"]) == 3


def test_drift_needs_data():
    assert client.get("/drift").json()["status"] in ("insufficient_data", "ok")
