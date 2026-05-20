# Customer-Churn-Prediction-using-XGBoost-
An end-to-end Machine Learning classification pipeline built with Python and XGBoost to predict customer churn and identify key attrition drivers using the Telco Customer Churn dataset.
# Customer Churn Prediction using XGBoost

## 📌 Project Overview
This repository contains an end-to-end Machine Learning classification project designed to predict customer attrition (churn). In the telecom and subscription industry, retaining existing customers is highly cost-effective compared to acquiring new ones. This project builds a predictive pipeline to proactively identify high-risk customers based on their demographics, account metrics, and usage patterns.

The project utilizes the industry-standard **Telco Customer Churn Dataset** and applies advanced gradient boosting via **XGBoost** to deliver robust predictions.

---

## 🛠️ Tech Stack & Libraries
* **Language:** Python
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning Framework:** Scikit-Learn, XGBoost
* **Data Preprocessing:** StandardScaler, One-Hot Encoding

---

## 🚀 Project Architecture & Pipeline
The predictive model follows a structured machine learning lifecycle:
1. **Data Ingestion:** Loading the Telco dataset and handling structural cleanup.
2. **Feature Engineering:** Converting categorical behavioral attributes (such as contract types and internet services) into numerical structures using One-Hot Encoding.
3. **Data Scaling & Splitting:** Dividing data into an 80/20 train-test split and standardizing continuous variables (`tenure`, `MonthlyCharges`) with `StandardScaler`.
4. **Model Training:** Training an **XGBoost Classifier** configured to parse non-linear relationships and high-dimensional interactions.
5. **Evaluation:** Verifying baseline stability using precision, recall, and confusion matrices.

---

## 📊 Evaluation Metrics & Results
The model was rigorously evaluated on the test set, yielding the following results:

* **Overall Accuracy:** 67.00%
* **Confusion Matrix:**
  ```text
  [[130  11]
   [ 55   4]]
