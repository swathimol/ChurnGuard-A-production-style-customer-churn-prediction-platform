import pandas as pd

ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Same feature engineering as the training notebook. Keep both in sync."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["tenure_group"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                                labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    df["charges_per_tenure"] = df["TotalCharges"] / (df["tenure"] + 1)
    df["num_addons"] = (df[ADDONS] == "Yes").sum(axis=1)
    df["charge_diff"] = df["MonthlyCharges"] - df["TotalCharges"] / (df["tenure"] + 1)
    return df
