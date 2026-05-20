import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

# Page configuration
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered"
)

# Title
st.title("❤️ Heart Disease Prediction App")
st.write("Predict heart disease using Logistic Regression Machine Learning Model")

st.sidebar.header("Patient Details")

# Input fields
age = st.sidebar.slider("Age", 20, 100, 50)
sex = st.sidebar.selectbox("Sex", [0, 1])
cp = st.sidebar.selectbox("Chest Pain Type", [0, 1, 2, 3])
trestbps = st.sidebar.slider("Resting Blood Pressure", 80, 200, 120)
chol = st.sidebar.slider("Cholesterol", 100, 600, 200)
fbs = st.sidebar.selectbox("Fasting Blood Sugar", [0, 1])
restecg = st.sidebar.selectbox("Rest ECG", [0, 1, 2])
thalach = st.sidebar.slider("Maximum Heart Rate", 60, 220, 150)
exang = st.sidebar.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.sidebar.slider("Oldpeak", 0.0, 6.0, 1.0)
slope = st.sidebar.selectbox("Slope", [0, 1, 2])
ca = st.sidebar.selectbox("Number of Major Vessels", [0, 1, 2, 3, 4])
thal = st.sidebar.selectbox("Thalassemia", [0, 1, 2, 3])

# Create dataframe
input_data = pd.DataFrame({
    'age': [age],
    'sex': [sex],
    'cp': [cp],
    'trestbps': [trestbps],
    'chol': [chol],
    'fbs': [fbs],
    'restecg': [restecg],
    'thalach': [thalach],
    'exang': [exang],
    'oldpeak': [oldpeak],
    'slope': [slope],
    'ca': [ca],
    'thal': [thal]
})
st.subheader("Entered Patient Data")
st.write(input_data)

# Scale data
input_scaled = scaler.transform(input_data)

# Prediction
if st.button("Predict"):
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("⚠️ High Chance of Heart Disease")
    else:
        st.success("✅ Low Chance of Heart Disease")

    st.subheader("Prediction Probability")
    st.write(f"No Disease Probability: {probability[0][0]*100:.2f}%")
    st.write(f"Disease Probability: {probability[0][1]*100:.2f}%")