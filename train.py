import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("dataset/loan_data.csv")

print("\nDataset Loaded")
print(df.head())

# -----------------------------
# Encode Categorical Column
# -----------------------------

le = LabelEncoder()
df["EmploymentType"] = le.fit_transform(df["EmploymentType"])

# Save encoder (important for app.py later)
os.makedirs("model", exist_ok=True)
joblib.dump(le, "model/encoder.pkl")

# -----------------------------
# Features & Target
# -----------------------------

X = df.drop(["RiskScore", "RiskCategory"], axis=1)
y = df["RiskScore"]

# -----------------------------
# Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Model Training
# -----------------------------

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=12
)

model.fit(X_train, y_train)

# -----------------------------
# Predictions
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n====================")
print("MODEL PERFORMANCE")
print("====================")
print(f"MAE: {mae:.2f}")
print(f"R2 Score: {r2:.2f}")

# -----------------------------
# Feature Importance
# -----------------------------

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# -----------------------------
# Save Model
# -----------------------------

joblib.dump(model, "model/model.pkl")

print("\nModel saved successfully in /model folder")