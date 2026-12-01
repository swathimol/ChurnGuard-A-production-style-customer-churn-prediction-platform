import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score, precision_score, recall_score

NUM = ["tenure", "MonthlyCharges", "TotalCharges",
       "charges_per_tenure", "num_addons", "charge_diff"]


def status(v):
    return "ok" if v < 0.1 else ("warn" if v < 0.2 else "drift")


def _psi(e, a):
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_num(ref, cur, bins=10):
    cuts = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    cuts[0], cuts[-1] = -np.inf, np.inf
    return _psi(np.histogram(ref, cuts)[0] / len(ref),
                np.histogram(cur, cuts)[0] / len(cur))


def psi_cat(ref, cur):
    ref, cur = ref.astype(str), cur.astype(str)
    cats = sorted(set(ref) | set(cur))
    e = ref.value_counts(normalize=True).reindex(cats).fillna(0).values
    a = cur.value_counts(normalize=True).reindex(cats).fillna(0).values
    return _psi(e, a)


def data_drift(ref: pd.DataFrame, cur: pd.DataFrame, share_threshold=0.3):
    rows = []
    for f in [c for c in ref.columns if c in cur.columns]:
        if f in NUM:
            v = psi_num(ref[f].values, cur[f].values)
            p = float(ks_2samp(ref[f], cur[f]).pvalue)
            rows.append({"feature": f, "type": "numeric", "psi": round(v, 4),
                         "ks_p_value": round(p, 4), "status": status(v)})
        else:
            v = psi_cat(ref[f], cur[f])
            rows.append({"feature": f, "type": "categorical", "psi": round(v, 4),
                         "ks_p_value": None, "status": status(v)})
    n_drift = sum(r["status"] == "drift" for r in rows)
    return {"features": sorted(rows, key=lambda r: -r["psi"]),
            "drifted_features": n_drift,
            "dataset_drift": n_drift / max(len(rows), 1) >= share_threshold}


def prediction_drift(ref_scores, cur_scores):
    v = psi_num(np.asarray(ref_scores), np.asarray(cur_scores))
    return {"psi": round(v, 4), "status": status(v),
            "ref_mean": round(float(np.mean(ref_scores)), 4),
            "cur_mean": round(float(np.mean(cur_scores)), 4)}


def performance(preds: pd.DataFrame, fb: pd.DataFrame, threshold,
                min_labels=30, min_auc=0.75):
    m = preds.merge(fb[["id", "actual"]], on="id")
    if len(m) < min_labels:
        return {"status": "insufficient_labels", "n_labels": len(m)}
    y, p = m["actual"].astype(int), m["proba"]
    pred = (p >= threshold).astype(int)
    auc = float(roc_auc_score(y, p)) if y.nunique() > 1 else None
    return {"status": "ok", "n_labels": len(m),
            "roc_auc": None if auc is None else round(auc, 4),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
            "alert": auc is not None and auc < min_auc}
