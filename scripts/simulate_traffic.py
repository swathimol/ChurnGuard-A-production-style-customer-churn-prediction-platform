"""Send realistic traffic to a running API.  Examples:
   python scripts/simulate_traffic.py --api http://localhost:8080 --n 200 --labels
   python scripts/simulate_traffic.py --api http://localhost:8080 --n 200 --drift
Needs artifacts/holdout_labeled.csv (saved from the notebook, see README)."""
import argparse
import pandas as pd
import requests

RAW = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
       "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
       "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
       "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]

ap = argparse.ArgumentParser()
ap.add_argument("--api", default="http://localhost:8080")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--drift", action="store_true", help="shift prices and tenure")
ap.add_argument("--labels", action="store_true", help="send true labels as feedback")
a = ap.parse_args()

df = pd.read_csv("artifacts/holdout_labeled.csv").sample(a.n, replace=True)
if a.drift:
    df["MonthlyCharges"] *= 1.3
    df["tenure"] = (df["tenure"] * 0.5).round().astype(int)
    df["Contract"] = "Month-to-month"
    df["TotalCharges"] = df["MonthlyCharges"] * df["tenure"]

res = requests.post(f"{a.api}/predict_batch", json=df[RAW].to_dict("records"), timeout=120)
res.raise_for_status()
ids = [r["id"] for r in res.json()]
print(f"Sent {len(ids)} predictions (drift={a.drift})")
if a.labels:
    for pid, y in zip(ids, df["Churn"]):
        requests.post(f"{a.api}/feedback", json={"prediction_id": pid, "actual_churn": int(y)})
    print("Sent feedback labels")
