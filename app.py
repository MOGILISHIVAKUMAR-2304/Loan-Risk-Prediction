import streamlit as st
import numpy as np
import joblib

# -----------------------------
# Load Model + Encoder
# -----------------------------

model = joblib.load("model/model.pkl")
encoder = joblib.load("model/encoder.pkl")

# -----------------------------
# Risk Level Function
# -----------------------------

def get_risk_level(score):
    if score <= 30:
        return "LOW", "green"
    elif score <= 60:
        return "MEDIUM", "orange"
    else:
        return "HIGH", "red"

# -----------------------------
# UI CONFIG
# -----------------------------

st.set_page_config(
    page_title="Loan Risk Predictor",
    page_icon="💰",
    layout="centered"
)

st.title("💰 Loan Risk Prediction System")
st.markdown("Predict **loan risk score (0–100%)** using Machine Learning")

# -----------------------------
# INPUT UI
# -----------------------------

age = st.slider("Age", 18, 70, 30)

income = st.number_input("Annual Income", 100000, 5000000, 500000)

employment = st.selectbox(
    "Employment Type",
    ["Salaried", "Self-Employed", "Business"]
)

experience = st.slider("Years of Experience", 0, 40, 5)

credit_score = st.slider("Credit Score", 300, 900, 650)

loan_amount = st.number_input("Loan Amount", 50000, 5000000, 500000)

loan_term = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60])

debt_ratio = st.slider("Debt Ratio", 0.0, 1.0, 0.3)

defaults = st.slider("Previous Defaults", 0, 5, 0)

open_accounts = st.slider("Open Credit Accounts", 1, 15, 3)

# -----------------------------
# Prediction Button
# -----------------------------

if st.button("Predict Risk"):

    # Encode employment type
    employment_encoded = encoder.transform([employment])[0]

    # Prepare input
    input_data = np.array([[
        age,
        income,
        employment_encoded,
        experience,
        credit_score,
        loan_amount,
        loan_term,
        debt_ratio,
        defaults,
        open_accounts
    ]])

    # Prediction
    predicted_score = model.predict(input_data)[0]

    level, color = get_risk_level(predicted_score)

    # -----------------------------
    # OUTPUT
    # -----------------------------

    st.subheader("📊 Prediction Result")

    st.metric(label="Risk Score", value=f"{predicted_score:.2f}%")

    if level == "LOW":
        st.success(f"Risk Level: {level}")

    elif level == "MEDIUM":
        st.warning(f"Risk Level: {level}")

    else:
        st.error(f"Risk Level: {level}")

    # -----------------------------
    # Explanation
    # -----------------------------

    st.subheader("📌 Risk Explanation")

    if credit_score < 600:
        st.write("⚠ Low Credit Score increases risk")

    if debt_ratio > 0.6:
        st.write("⚠ High Debt Ratio increases risk")

    if defaults > 0:
        st.write("⚠ Previous loan defaults detected")

    if income < 500000:
        st.write("⚠ Low income increases risk")

    if experience < 2:
        st.write("⚠ Low experience increases risk")

    st.success("Prediction completed successfully 🚀")