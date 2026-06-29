import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
st.title("IBM Churn Prediction Dashboard")

# Load trained model using absolute path
BASE_DIR = Path(__file__).resolve().parent.parent
model_path = BASE_DIR / "models" / "churn_model.pkl"
model = joblib.load(model_path)

st.header("Predict Customer Churn")

tenure = st.slider(
    "Tenure (Months)",
    0,
    72,
    12
)

contract = st.selectbox(
    "Contract",
    [
        "Month-to-month",
        "One year",
        "Two year"
    ]
)

monthly = st.number_input(
    "Monthly Charges",
    18.0,
    120.0,
    70.0
)

total = st.number_input(
    "Total Charges",
    0.0,
    9000.0,
    1500.0
)

# Prepare input dataframe
if st.button("Predict Churn"):

    new_customer = pd.DataFrame({
        "tenure": [tenure],
        "Contract": [contract],
        "MonthlyCharges": [monthly],
        "TotalCharges": [total]
    })

    prediction = model.predict(new_customer)[0]
    probability = model.predict_proba(new_customer)[0][1]

    if prediction == "Yes":
        st.error("High Risk of Churn")
    else:
        st.success("Customer Likely to Stay")

    st.write(f"Churn Probability: {probability:.2%}")
