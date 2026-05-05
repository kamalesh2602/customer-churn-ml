import pandas as pd
from src.utils import get_path_from_root

def load_data():
    path = get_path_from_root("data", "telco_churn.xlsx")
    df = pd.read_excel(path)

    # Normalize columns
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Map dataset → standard names
    df.rename(columns={
        "churn_label": "churn",
        "tenure_months": "tenure"
    }, inplace=True)

    return df