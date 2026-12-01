import json, os, time, uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel

from app.features import engineer
from monitoring import drift

ART = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
LOG = Path(os.getenv("LOG_DIR", "logs")); LOG.mkdir(parents=True, exist_ok=True)
PRED_LOG, FB_LOG = LOG / "predictions.jsonl", LOG / "feedback.jsonl"
MIN_ROWS = int(os.getenv("MIN_DRIFT_ROWS", "50"))
WINDOW = int(os.getenv("DRIFT_WINDOW", "1000"))

pre = joblib.load(ART / "preprocessor.joblib")
model = joblib.load(ART / "model.joblib")
iso = joblib.load(ART / "calibrator.joblib")
cfg = json.load(open(ART / "config.json"))
FEATURES, THRESHOLD = cfg["features"], cfg["threshold"]
ref = pd.read_csv(ART / "reference_data.csv")


def score(df: pd.DataFrame):
    X = pd.DataFrame(pre.transform(df), columns=FEATURES)
    return X, iso.predict(model.predict_proba(X)[:, 1])


def reasons(X, k=3):
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    return [[{"feature": FEATURES[i], "impact": round(float(r[i]), 3)}
             for i in np.argsort(-np.abs(r))[:k]] for r in contrib]


REF_SCORES = score(ref)[1]


class Customer(BaseModel):
    gender: str; SeniorCitizen: int; Partner: str; Dependents: str
    tenure: int; PhoneService: str; MultipleLines: str; InternetService: str
    OnlineSecurity: str; OnlineBackup: str; DeviceProtection: str
    TechSupport: str; StreamingTV: str; StreamingMovies: str
    Contract: str; PaperlessBilling: str; PaymentMethod: str
    MonthlyCharges: float; TotalCharges: float


class Feedback(BaseModel):
    prediction_id: str
    actual_churn: int


def _read(path):
    if not path.exists():
        return pd.DataFrame()
    with open(path) as f:
        return pd.DataFrame([json.loads(l) for l in f]).tail(WINDOW)


def _predict(customers):
    df = engineer(pd.DataFrame([c.model_dump() for c in customers]))
    X, p = score(df)
    why = reasons(X)
    out = []
    with open(PRED_LOG, "a") as f:
        for i in range(len(df)):
            pid = uuid.uuid4().hex
            rec = json.loads(df.iloc[[i]].to_json(orient="records"))[0]
            f.write(json.dumps({"id": pid, "ts": time.time(), "proba": float(p[i]), **rec}) + "\n")
            out.append({"id": pid, "churn_probability": round(float(p[i]), 4),
                        "churn_risk": "high" if p[i] >= THRESHOLD else "low",
                        "threshold": THRESHOLD, "top_reasons": why[i]})
    return out


app = FastAPI(title="Churn Prediction API", version="1.0")


@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD}


@app.post("/predict")
def predict(c: Customer):
    return _predict([c])[0]


@app.post("/predict_batch")
def predict_batch(cs: list[Customer]):
    return _predict(cs)


@app.post("/feedback")
def feedback(fb: Feedback):
    with open(FB_LOG, "a") as f:
        f.write(json.dumps({"id": fb.prediction_id, "actual": fb.actual_churn, "ts": time.time()}) + "\n")
    return {"status": "recorded"}


@app.get("/drift")
def drift_report():
    preds = _read(PRED_LOG)
    if len(preds) < MIN_ROWS:
        return {"status": "insufficient_data", "n_predictions": len(preds), "needed": MIN_ROWS}
    cur = preds[[c for c in ref.columns if c in preds.columns]]
    fb = _read(FB_LOG)
    return {"status": "ok", "n_predictions": len(preds),
            "data_drift": drift.data_drift(ref, cur),
            "prediction_drift": drift.prediction_drift(REF_SCORES, preds["proba"].values),
            "performance": drift.performance(preds, fb, THRESHOLD) if len(fb) else
                           {"status": "no_labels"}}
