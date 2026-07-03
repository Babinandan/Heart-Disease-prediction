import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# PAGE CONFIGURATION
st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

#  STEP 1: LOAD AND PREPROCESS DATA 
@st.cache_data # Cache data so it doesn't reload on every click
def load_and_train():
    df = pd.read_csv('dataset_ori.csv')
    
    # Categorical columns for dummy variables
    cat_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
    df_processed = pd.get_dummies(df, columns=cat_cols)
    
    # Scaling
    scaler = StandardScaler()
    scale_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    # Fit and transform on the dataframe
    df_processed[scale_cols] = scaler.fit_transform(df_processed[scale_cols])
    
    # Split features and target
    X = df_processed.drop('target', axis=1)
    y = df_processed['target']
    
    # Train the best model identified in your project (KNN with 8 neighbors)
    model = KNeighborsClassifier(n_neighbors=8)
    model.fit(X, y)
    
    return model, scaler, X.columns

model, scaler, model_columns = load_and_train()

# STEP 2: FRONTEND UI 
st.title("❤️ Heart Disease Prediction Tool")
st.markdown("Enter the patient details below to predict the risk of heart disease.")

# Creating columns for a cleaner layout
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Male" if x == 1 else "Female")
    cp = st.selectbox("Chest Pain Type (0-3)", options=[0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=120)
    chol = st.number_input("Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)

with col2:
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda x: "True" if x == 1 else "False")
    restecg = st.selectbox("Resting ECG Results", options=[0, 1, 2])
    thalach = st.number_input("Max Heart Rate Achieved", min_value=50, max_value=250, value=150)
    exang = st.selectbox("Exercise Induced Angina", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    oldpeak = st.number_input("ST Depression", min_value=0.0, max_value=10.0, value=1.0, step=0.1)

# Additional features
slope = st.selectbox("Slope of Peak Exercise ST Segment", options=[0, 1, 2])
ca = st.selectbox("Number of Major Vessels (0-3)", options=[0, 1, 2, 3])
thal = st.selectbox("Thalassemia (1=normal, 2=fixed defect, 3=reversable defect)", options=[1, 2, 3])

# STEP 3: PREDICTION LOGIC 
if st.button("Predict Results"):
    # Create a dataframe for the input
    input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
                             columns=['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'])
    
    # Apply the same dummy variable logic as the model
    input_processed = pd.get_dummies(input_data, columns=['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal'])
    
    # Ensure all columns from training are present (filling missing dummies with 0)
    for col in model_columns:
        if col not in input_processed.columns:
            input_processed[col] = 0
    
       # Reorder columns to match training EXACTLY
    input_processed = input_processed[model_columns]
    
    # Scale numerical inputs
    scale_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak'] # <-- ADD THIS LINE BACK
    input_processed[scale_cols] = scaler.transform(input_processed[scale_cols])
    # Prediction
    prediction = model.predict(input_processed)
    probability = model.predict_proba(input_processed)

    # STEP 4: DISPLAY RESULTS (CORRECTED LABELS) 
    st.divider()
    
    # CORRECTED LOGIC: 1 = Heart Disease, 0 = Healthy
    if prediction[0] == 1:
        st.error(f"### Prediction: Heart Disease Detected")
        # probability[0][1] gets the confidence score for Class 1 (Disease)
        st.warning(f"Confidence: {probability[0][1]*100:.2f}%")
    else:
        st.success(f"### Prediction: No Heart Disease")
        # probability[0][0] gets the confidence score for Class 0 (Healthy)
        st.info(f"Confidence: {probability[0][0]*100:.2f}%")
