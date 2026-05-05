import os
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import get_path_from_root
from src.data_ingestion import load_data

OUTPUT_DIR = get_path_from_root("outputs")

def save(fig, name):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUTPUT_DIR, name))


def run_eda():
    df = load_data()

    fig, ax = plt.subplots()
    sns.countplot(x="churn", data=df, ax=ax)
    save(fig, "churn.png")

    fig, ax = plt.subplots()
    sns.boxplot(x="churn", y="monthly_charges", data=df, ax=ax)
    save(fig, "charges.png")

    fig, ax = plt.subplots()
    sns.boxplot(x="churn", y="tenure", data=df, ax=ax)
    save(fig, "tenure.png")


if __name__ == "__main__":
    run_eda()
    print("EDA saved")