from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("models/loan_approval_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    applicant = {
        "Gender": int(request.form["Gender"]),
        "Married": int(request.form["Married"]),
        "Dependents": int(request.form["Dependents"]),
        "Education": int(request.form["Education"]),
        "Self_Employed": int(request.form["Self_Employed"]),
        "ApplicantIncome": float(request.form["ApplicantIncome"]),
        "CoapplicantIncome": float(request.form["CoapplicantIncome"]),
        "LoanAmount": float(request.form["LoanAmount"]),
        "Loan_Amount_Term": float(request.form["Loan_Amount_Term"]),
        "Credit_History": float(request.form["Credit_History"]),
        "Property_Area": int(request.form["Property_Area"])
    }

    data = pd.DataFrame([applicant])

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1] * 100

    if prediction == 1:
        status = "Approved"
    else:
        status = "Rejected"

    return render_template(
        "result.html",
        status=status,
        probability=round(probability, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)