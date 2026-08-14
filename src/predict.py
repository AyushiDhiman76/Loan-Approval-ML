import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/loan_approval_model.pkl")

def predict_loan(applicant_data):

    data = pd.DataFrame([applicant_data])

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        status = "Approved"
    else:
        status = "Rejected"

    return status, probability


# Example applicant
applicant = {
    "Gender": 1,
    "Married": 1,
    "Dependents": 0,
    "Education": 1,
    "Self_Employed": 0,
    "ApplicantIncome": 5000,
    "CoapplicantIncome": 1500,
    "LoanAmount": 120,
    "Loan_Amount_Term": 360,
    "Credit_History": 1,
    "Property_Area": 2
}

status, probability = predict_loan(applicant)

print("Loan Status:", status)
print("Approval Probability:", round(probability * 100, 2), "%")