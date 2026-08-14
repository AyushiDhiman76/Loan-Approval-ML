# Loan Approval Prediction

A beginner-level Machine Learning project that predicts whether a loan application is likely to be approved based on applicant and loan-related information.

## Features

- Loan approval prediction
- Applicant details input form
- Approval probability
- Machine Learning model
- Flask web application
- Simple and responsive interface

## Machine Learning

The project uses the Loan Prediction dataset containing applicant, financial, credit history, and property information.

Models explored:

- Logistic Regression
- Random Forest

### Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 86.18% |
| Random Forest | 83.74% |

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Flask
- HTML
- CSS
- Joblib

## Project Structure

```text
Loan-Approval-ML/
│
├── app/
│   ├── app.py
│   └── templates/
│       ├── index.html
│       └── result.html
│
├── dataset/
│   └── loan-prediction-dataset.csv
│
├── models/
│   └── loan_approval_model.pkl
│
├── notebooks/
│   └── Loan_Approval_Analysis.ipynb
│
├── src/
│   └── predict.py
│
└── README.md

How to Run
1. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn flask joblib

2. Run the Flask application
python app/app.py

3. Open in browser
http://127.0.0.1:5000