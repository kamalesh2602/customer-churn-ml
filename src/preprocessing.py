import pandas as pd

def preprocess(df):
    df = df.copy()

    # Convert numeric
    if "total_charges" in df.columns:
        df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")

    # Target encoding
    if "churn" in df.columns:
        df["churn"] = df["churn"].map({"Yes": 1, "No": 0})

    # Drop unnecessary columns
    drop_cols = [
        "customerid", "count", "country", "state", "city",
        "zip_code", "lat_long", "latitude", "longitude",
        "churn_reason", "churn_score", "cltv"
    ]

    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    df.dropna(inplace=True)

    df = pd.get_dummies(df, drop_first=True)

    return df