import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from src.data_ingestion import load_data
from src.preprocessing import preprocess
from src.utils import get_path_from_root


def train():
    df = load_data()
    df = preprocess(df)

    X = df.drop("churn", axis=1)
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    return model, X.columns


def save_artifacts(model, columns):
    model_dir = get_path_from_root("models")
    os.makedirs(model_dir, exist_ok=True)

    with open(os.path.join(model_dir, "model.pkl"), "wb") as f:
        pickle.dump(model, f)

    with open(os.path.join(model_dir, "columns.pkl"), "wb") as f:
        pickle.dump(columns, f)


if __name__ == "__main__":
    model, cols = train()
    save_artifacts(model, cols)
    print("✅ Model trained and saved")