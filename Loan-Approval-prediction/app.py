import streamlit as st
import pickle
import numpy as np

# Load trained model
model = pickle.load(open("loan_model.pkl", "rb"))

# App title
st.title("Loan Approval Prediction App")

st.write("Enter applicant details below:")

# User inputs
Gender = st.selectbox("Gender", ["Male", "Female"])

Married = st.selectbox("Married", ["Yes", "No"])

Dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])

Education = st.selectbox("Education", ["Graduate", "Not Graduate"])

Self_Employed = st.selectbox("Self Employed", ["Yes", "No"])

ApplicantIncome = st.number_input("Applicant Income")

CoapplicantIncome = st.number_input("Coapplicant Income")

LoanAmount = st.number_input("Loan Amount")

Loan_Amount_Term = st.number_input("Loan Amount Term")

Credit_History = st.selectbox("Credit History", [1.0, 0.0])

Property_Area = st.selectbox(
    "Property Area",
    ["Urban", "Rural", "Semiurban"]
)

# -----------------------------------------
# MANUAL ENCODING
# -----------------------------------------

Gender = 1 if Gender == "Male" else 0

Married = 1 if Married == "Yes" else 0

Dependents_mapping = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3+": 3
}

Dependents = Dependents_mapping[Dependents]

Education = 0 if Education == "Graduate" else 1

Self_Employed = 1 if Self_Employed == "Yes" else 0

Property_Area_mapping = {
    "Rural": 0,
    "Semiurban": 1,
    "Urban": 2
}

Property_Area = Property_Area_mapping[Property_Area]

# -----------------------------------------
# PREDICTION
# -----------------------------------------

if st.button("Predict"):

    input_data = np.array([[
        Gender,
        Married,
        Dependents,
        Education,
        Self_Employed,
        ApplicantIncome,
        CoapplicantIncome,
        LoanAmount,
        Loan_Amount_Term,
        Credit_History,
        Property_Area
    ]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Rejected")