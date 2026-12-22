import os
import requests
import streamlit as st

st.set_page_config(page_title="Kaveri FinServe Loan Risk Scorer")
st.title("Kaveri FinServe - Loan Risk Scorer")

with st.form("loan_form"):
    col1, col2 = st.columns(2)
    with col1:
        monthly_income_inr = st.number_input("Monthly income (INR)", min_value=1000, value=60000, step=1000)
        tenure_months = st.selectbox("Tenure (months)", [12, 24, 36, 48, 60], index=2)
        existing_emi_inr = st.number_input("Existing EMI (INR)", min_value=0, value=5000, step=500)
    with col2:
        loan_amount_inr = st.number_input("Loan amount (INR)", min_value=1000, value=200000, step=5000)
        credit_score = st.number_input("Credit score", min_value=300, max_value=900, value=700, step=10)
    submitted = st.form_submit_button("Check Risk")

if submitted:
    payload = {
        "monthly_income_inr": monthly_income_inr,
        "loan_amount_inr": loan_amount_inr,
        "tenure_months": tenure_months,
        "credit_score": credit_score,
        "existing_emi_inr": existing_emi_inr,
    }
    api_url = os.environ.get("API_URL")
    if api_url:
        resp = requests.post(f"{api_url.rstrip('/')}/score", json=payload, timeout=10)
        resp.raise_for_status()
        result = resp.json()
    else:
        from scoring import score_application
        result = score_application(payload)

    decision = result["decision"]
    prob = result["default_probability"]

    if decision == "Approve":
        st.success(f"Decision: {decision}")
    elif decision == "Review":
        st.warning(f"Decision: {decision}")
    else:
        st.error(f"Decision: {decision}")

    st.metric("Default Probability", f"{prob:.3f}")
