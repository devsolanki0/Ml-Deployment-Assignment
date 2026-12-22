from pathlib import Path
import joblib
import pandas as pd

FEATURES = [
    "monthly_income_inr",
    "loan_amount_inr",
    "tenure_months",
    "credit_score",
    "existing_emi_inr",
]

MODEL_PATH = Path(__file__).parent / "loan_model.joblib"
model = joblib.load(MODEL_PATH)


def score_application(data):
    row = pd.DataFrame([[data[col] for col in FEATURES]], columns=FEATURES)
    prob = round(float(model.predict_proba(row)[0][1]), 3)
    if prob < 0.30:
        decision = "Approve"
    elif prob < 0.60:
        decision = "Review"
    else:
        decision = "Reject"
    return {"default_probability": prob, "decision": decision}
