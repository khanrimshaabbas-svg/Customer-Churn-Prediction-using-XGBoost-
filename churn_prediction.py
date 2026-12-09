"""
Telco Customer Churn Prediction (XGBoost)
Author: Rimsha Abbas
-----------------------------------------
Predicts whether a telecom customer will leave (churn) using the
IBM Telco Customer Churn dataset and an XGBoost classifier.

Dataset: WA_Fn-UseC_-Telco-Customer-Churn.csv  (place it in the data/ folder)
Run:     python churn_prediction.py
"""

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42

# ==========================================
# STEP 1: DATA INGESTION
# ==========================================
df = pd.read_csv(DATA_PATH)

print("--- Dataset Snapshot ---")
print(df.head(), "\n")

# ==========================================
# STEP 2: DATA CLEANING & FEATURE ENGINEERING
# ==========================================
# customerID is just an identifier, not a useful feature
df = df.drop(columns=["customerID"])

# TotalCharges is stored as text; blank values become NaN and are dropped
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

# Target: Yes -> 1 (customer left), No -> 0 (customer stayed)
y = df["Churn"].map({"Yes": 1, "No": 0})
X = df.drop(columns=["Churn"])

# One-hot encode all text (categorical) columns
categorical_cols = X.select_dtypes(include="object").columns.tolist()
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# ==========================================
# STEP 3: DATA SPLITTING & SCALING
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# ==========================================
# STEP 4: MODEL TRAINING (XGBOOST)
# ==========================================
print("Training the XGBoost Classifier...")
model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=RANDOM_STATE,
)
model.fit(X_train, y_train)

# ==========================================
# STEP 5: EVALUATION
# ==========================================
y_pred = model.predict(X_test)

print("\n================ EVALUATION METRICS ================")
print(f"Accuracy Score: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
