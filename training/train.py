"""Reproducible training pipeline: MLflow tracking + registry + champion/challenger gate.

Run from the project root:
    python -m training.train --data data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""
import argparse, json, os, shutil
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.features import engineer   # same feature code the API uses (no train/serve skew)

NUM = ["tenure", "MonthlyCharges", "TotalCharges", "charges_per_tenure", "num_addons", "charge_diff"]
MODEL_NAME = "churn-model"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-estimators", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--value-saved", type=float, default=500, help="value of retaining a churner")
    ap.add_argument("--cost-offer", type=float, default=50, help="cost of a retention offer")
    ap.add_argument("--force", action="store_true", help="promote to champion even if not better")
    return ap.parse_args()


def net_value(y, p, t, v, c):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    return tp * (v - c) - fp * c


def main():
    a = parse()
    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_experiment("churn-prediction")

    # ---- data ----
    raw = pd.read_csv(a.data)
    raw["Churn"] = raw["Churn"].map({"Yes": 1, "No": 0})
    df = engineer(raw.drop(columns=["customerID"]))
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=a.seed)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=a.seed)

    # ---- preprocessing (fit on train only) ----
    cat = [c for c in X.columns if c not in NUM and c != "SeniorCitizen"]
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ("pass", "passthrough", ["SeniorCitizen"]),
    ])
    feats = list(pre.fit(X_tr).get_feature_names_out())
    tf = lambda d: pd.DataFrame(pre.transform(d), columns=feats, index=d.index)
    Xtr, Xval, Xte = tf(X_tr), tf(X_val), tf(X_te)

    # ---- model ----
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    params = dict(n_estimators=a.n_estimators, learning_rate=a.lr, max_depth=a.max_depth,
                  subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                  eval_metric="aucpr", early_stopping_rounds=50, random_state=a.seed, n_jobs=-1)
    model = xgb.XGBClassifier(**params).fit(Xtr, y_tr, eval_set=[(Xval, y_val)], verbose=False)

    # ---- calibration + business-cost threshold (validation set) ----
    iso = IsotonicRegression(out_of_bounds="clip").fit(model.predict_proba(Xval)[:, 1], y_val)
    val_p = iso.predict(model.predict_proba(Xval)[:, 1])
    ts = np.linspace(0.05, 0.95, 91)
    best_t = float(ts[int(np.argmax([net_value(y_val.values, val_p, t, a.value_saved, a.cost_offer) for t in ts]))])

    # ---- final test metrics ----
    te_p = iso.predict(model.predict_proba(Xte)[:, 1])
    te_pred = (te_p >= best_t).astype(int)
    metrics = {
        "test_roc_auc": roc_auc_score(y_te, te_p),
        "test_pr_auc": average_precision_score(y_te, te_p),
        "test_precision": precision_score(y_te, te_pred),
        "test_recall": recall_score(y_te, te_pred),
        "test_net_value_per_customer": net_value(y_te.values, te_p, best_t, a.value_saved, a.cost_offer) / len(y_te),
        "threshold": best_t, "best_iteration": int(model.best_iteration),
    }

    # ---- bundle everything the API needs ----
    out = Path("artifacts_out"); shutil.rmtree(out, ignore_errors=True); out.mkdir()
    joblib.dump(pre, out / "preprocessor.joblib")
    joblib.dump(model, out / "model.joblib")
    joblib.dump(iso, out / "calibrator.joblib")
    json.dump({"threshold": best_t, "features": feats}, open(out / "config.json", "w"))
    X_tr.to_csv(out / "reference_data.csv", index=False)
    pd.concat([X_te, y_te], axis=1).to_csv(out / "holdout_labeled.csv", index=False)

    with mlflow.start_run() as run:
        mlflow.log_params({k: v for k, v in params.items() if k != "eval_metric"})
        mlflow.log_params({"seed": a.seed, "value_saved": a.value_saved, "cost_offer": a.cost_offer,
                           "n_train": len(X_tr), "data_file": Path(a.data).name})
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(out), artifact_path="bundle")
        mlflow.xgboost.log_model(model, artifact_path="model")

        # ---- registry + champion/challenger gate ----
        client = MlflowClient()
        champ_pr = None
        try:
            champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
            champ_pr = client.get_run(champ.run_id).data.metrics.get("test_pr_auc")
        except Exception:
            pass
        mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME)
        client.set_registered_model_alias(MODEL_NAME, "challenger", mv.version)
        better = champ_pr is None or metrics["test_pr_auc"] >= champ_pr
        if better or a.force:
            client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        mlflow.set_tag("promoted", str(bool(better or a.force)))

    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))
    print(f"Registered {MODEL_NAME} v{mv.version}. Previous champion test PR-AUC: {champ_pr}")
    print("PROMOTED to champion" if (better or a.force) else "NOT promoted (did not beat champion)")


if __name__ == "__main__":
    main()
