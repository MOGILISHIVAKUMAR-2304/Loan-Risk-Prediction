import pandas as pd
import numpy as np
import os

# -----------------------------
# Generate Synthetic Loan Dataset
# -----------------------------

np.random.seed(42)

num_records = 5000

ages = np.random.randint(21, 60, num_records)

annual_income = np.random.randint(200000, 2500000, num_records)

employment_type = np.random.choice(
    ["Salaried", "Self-Employed", "Business"],
    num_records,
    p=[0.6, 0.25, 0.15]
)

experience = np.random.randint(0, 35, num_records)

credit_score = np.random.randint(300, 901, num_records)

loan_amount = np.random.randint(50000, 3000000, num_records)

loan_term = np.random.choice(
    [12, 24, 36, 48, 60],
    num_records
)

debt_ratio = np.round(
    np.random.uniform(0.05, 0.9, num_records),
    2
)

previous_defaults = np.random.choice(
    [0, 1, 2, 3],
    num_records,
    p=[0.72, 0.18, 0.07, 0.03]
)

open_credit_accounts = np.random.randint(1, 12, num_records)

# -----------------------------
# Risk Calculation
# -----------------------------

risk = []

for i in range(num_records):

    score = 0

    # Credit Score
    if credit_score[i] < 500:
        score += 45
    elif credit_score[i] < 650:
        score += 25
    else:
        score += 5

    # Income
    if annual_income[i] < 400000:
        score += 25
    elif annual_income[i] < 800000:
        score += 12

    # Debt Ratio
    if debt_ratio[i] > 0.70:
        score += 25
    elif debt_ratio[i] > 0.50:
        score += 15

    # Defaults
    score += previous_defaults[i] * 12

    # Experience
    if experience[i] < 2:
        score += 10

    # Loan Amount
    if loan_amount[i] > 1500000:
        score += 12

    # Employment
    if employment_type[i] == "Business":
        score += 5
    elif employment_type[i] == "Self-Employed":
        score += 3

    # Noise for realism
    score += np.random.randint(-5, 6)

    score = max(0, min(score, 100))

    risk.append(score)

# -----------------------------
# Risk Category
# -----------------------------

risk_category = []

for score in risk:

    if score <= 30:
        risk_category.append("Low")

    elif score <= 60:
        risk_category.append("Medium")

    else:
        risk_category.append("High")

# -----------------------------
# Create DataFrame
# -----------------------------

df = pd.DataFrame({

    "Age": ages,
    "AnnualIncome": annual_income,
    "EmploymentType": employment_type,
    "Experience": experience,
    "CreditScore": credit_score,
    "LoanAmount": loan_amount,
    "LoanTerm": loan_term,
    "DebtRatio": debt_ratio,
    "PreviousDefaults": previous_defaults,
    "OpenCreditAccounts": open_credit_accounts,
    "RiskScore": risk,
    "RiskCategory": risk_category

})

# -----------------------------
# Save Dataset
# -----------------------------

os.makedirs("dataset", exist_ok=True)

df.to_csv("dataset/loan_data.csv", index=False)

print("=" * 50)
print("Dataset Generated Successfully!")
print("=" * 50)

print(df.head())

print("\nDataset Shape:", df.shape)

print("\nSaved To:")
print("dataset/loan_data.csv")