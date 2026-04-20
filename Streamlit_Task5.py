# =========================================
# TASK 5: STREAMLIT CHURN APP (FULL SOLUTION)
# =========================================

import pandas as pd
import numpy as np
import joblib
import os

import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression


# =========================================
# PART A: TRAIN MODEL (ONLY IF NOT EXISTS)
# =========================================

MODEL_FILE = "churn_model.pkl"

if not os.path.exists(MODEL_FILE):

    print("Training model...")

    # Load dataset
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

    # Select required features
    df = df[['tenure', 'MonthlyCharges', 'TotalCharges',
             'Contract', 'InternetService', 'Churn']]

    # Handle missing values
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()

    # Encode target
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Split data
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    # Column types
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    cat_cols = ['Contract', 'InternetService']

    # Preprocessing
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(), cat_cols)
    ])

    # Pipeline (VERY IMPORTANT)
    pipeline = Pipeline([
        ('preprocessing', preprocessor),
        ('model', LogisticRegression())
    ])

    # Train
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)

    # Save model
    joblib.dump(pipeline, MODEL_FILE)

    print("Model trained and saved!")


# =========================================
# PART B: STREAMLIT APP
# =========================================

# Load model
model = joblib.load(MODEL_FILE)

# UI
st.title("Customer Churn Prediction App")

st.write("Enter customer details to predict churn:")

# Inputs
tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 50.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0, 500.0)

contract = st.selectbox("Contract Type", [
    "Month-to-month", "One year", "Two year"
])

internet_service = st.selectbox("Internet Service", [
    "DSL", "Fiber optic", "No"
])

# Prediction
if st.button("Predict"):

    input_data = pd.DataFrame({
        'tenure': [tenure],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges],
        'Contract': [contract],
        'InternetService': [internet_service]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    # Output
    if prediction == 1:
        st.error("Customer will Churn")
    else:
        st.success("Customer will Stay")

    st.write(f"Probability of Churn: {probability:.2f}")