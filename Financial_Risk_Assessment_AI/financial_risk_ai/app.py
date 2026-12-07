"""Streamlit web app: run with `streamlit run app.py`."""
import os

import streamlit as st

from risk_predict import assess

st.set_page_config(page_title="AI Financial Risk Assessment", page_icon="💹")
st.title("💹 Automated Financial Risk Assessment")
st.caption("Enter applicant details to estimate default risk using a trained ML model.")

if not os.path.exists("risk_model.joblib"):
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", 18, 100, 35)
    income = st.number_input("Yearly income", 10000, 10000000, 600000, step=10000)
    loan_amount = st.number_input("Loan amount", 1000, 10000000, 400000, step=10000)
    credit_score = st.slider("Credit score", 300, 850, 680)
with col2:
    employment_years = st.number_input("Years employed", 0.0, 50.0, 5.0, step=0.5)
    num_open_accounts = st.number_input("Open accounts", 0, 50, 5)
    num_late_payments = st.number_input("Late payments", 0, 50, 0)
    credit_utilization = st.slider("Credit utilization", 0.0, 1.0, 0.3)

if st.button("Assess Risk", type="primary"):
    result = assess(
        {
            "age": age,
            "income": income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "employment_years": employment_years,
            "num_open_accounts": num_open_accounts,
            "num_late_payments": num_late_payments,
            "credit_utilization": credit_utilization,
        }
    )
    cat = result["risk_category"]
    color = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}[cat]
    st.markdown(f"### Risk Category: :{color}[{cat}]")
    st.metric("Default probability", f"{result['default_probability']:.1%}")
    st.progress(min(result["default_probability"], 1.0))
