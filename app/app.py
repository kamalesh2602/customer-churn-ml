import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import pickle

from src.utils import get_path_from_root

st.set_page_config(page_title="Churn Prediction", layout="centered")

# Load model
model = pickle.load(open(get_path_from_root("models", "model.pkl"), "rb"))
columns = pickle.load(open(get_path_from_root("models", "columns.pkl"), "rb"))

st.title("🔮 Customer Churn Prediction")

# Inputs
tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly = st.number_input("Monthly Charges", value=70.0)
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

if st.button("Predict"):

    input_df = pd.DataFrame([{
        "tenure": tenure,
        "monthly_charges": monthly,
        "contract": contract,
        "internet_service": internet
    }])

    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=columns, fill_value=0)

    pred = model.predict(input_df)[0]

    if pred == 1:
        st.error("Customer likely to churn")
    else:
        st.success("Customer likely to stay")