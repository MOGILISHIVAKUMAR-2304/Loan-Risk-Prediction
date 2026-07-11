import numpy as np
import joblib

# -----------------------------
# Load Model + Encoder
# -----------------------------

model = joblib.load("model/model.pkl")
encoder = joblib.load("model/encoder.pkl")

# -----------------------------
# Risk Category Function
# -----------------------------

def get_risk_level(score):
    if score <= 30:
        return "LOW"
    elif score <= 60:
        return "MEDIUM"
    else:
        return "HIGH"

# -----------------------------
# User Input Function
# -----------------------------

def predict_risk():

    print("\n==============================")
    print(" LOAN RISK PREDICTION SYSTEM ")
    print("==============================\n")

    age = int(input("Age: "))
    income = int(input("Annual Income: "))
    
    employment = input("Employment Type (Salaried/Self-Employed/Business): ")
    employment_encoded = encoder.transform([employment])[0]

    experience = int(input("Years of Experience: "))
    credit_score = int(input("Credit Score (300-900): "))
    loan_amount = int(input("Loan Amount: "))
    loan_term = int(input("Loan Term (in months): "))
    debt_ratio = float(input("Debt Ratio (0-1): "))
    defaults = int(input("Previous Defaults: "))
    open_accounts = int(input("Open Credit Accounts: "))

    # -----------------------------
    # Prepare Input
    # -----------------------------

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

    # -----------------------------
    # Prediction
    # -----------------------------

    predicted_score = model.predict(input_data)[0]

    risk_level = get_risk_level(predicted_score)

    # -----------------------------
    # Output
    # -----------------------------

    print("\n==============================")
    print(" RESULT ")
    print("==============================")

    print(f"Predicted Risk Score: {predicted_score:.2f}%")
    print(f"Risk Level: {risk_level}")

    # -----------------------------
    # Simple Explanation Logic
    # -----------------------------

    print("\nReasons:")

    if credit_score < 600:
        print("- Low Credit Score increases risk")

    if debt_ratio > 0.6:
        print("- High Debt Ratio increases risk")

    if defaults > 0:
        print("- Previous loan defaults detected")

    if income < 500000:
        print("- Low income compared to loan risk")

    if experience < 2:
        print("- Low work experience")

    print("\nPrediction completed successfully!")

# -----------------------------
# Run Program
# -----------------------------

if __name__ == "__main__":
    predict_risk()