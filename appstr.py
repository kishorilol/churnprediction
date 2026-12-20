import pickle
import pandas as pd
import streamlit as st

model=pickle.load(open('models/churn_model.pkl','rb'))

st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="centered"
)

st.title("Customer Churn Prediction")
st.write("Enter the customer details to predict if they are likey to leave the service")

# Categorical inputs
gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
phone = st.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.selectbox(
    "Multiple Lines",
    ["Yes", "No", "No phone service"]
)
internet = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)
online_security = st.selectbox(
    "Online Security",
    ["Yes", "No", "No internet service"]
)
online_backup = st.selectbox(
    "Online Backup",
    ["Yes", "No", "No internet service"]
)
device_protection = st.selectbox(
    "Device Protection",
    ["Yes", "No", "No internet service"]
)
tech_support = st.selectbox(
    "Tech Support",
    ["Yes", "No", "No internet service"]
)
streaming_tv = st.selectbox(
    "Streaming TV",
    ["Yes", "No", "No internet service"]
)
streaming_movies = st.selectbox(
    "Streaming Movies",
    ["Yes", "No", "No internet service"]
)
contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)
paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
payment = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

# Numerical inputs
tenure = st.number_input(
    "Tenure (Months)", min_value=0, max_value=72, value=12
)
monthly_charges = st.number_input(
    "Monthly Charges", min_value=0.0, value=55.5
)
total_charges = st.number_input(
    "Total Charges", min_value=0.0, value=666.0
)

# Prediction
if st.button("Predict Churn"):
    customer = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }
    customer_df = pd.DataFrame([customer])
    prediction = model.predict(customer_df)[0]
    probability = model.predict_proba(customer_df)[0][1]
    st.subheader("Prediction Result")
    st.metric("Churn Probability", f"{probability:.2%}")
    if prediction == 1:
        st.error("This customer is likely to churn.")
    else:
        st.success("This customer is likely to stay.")