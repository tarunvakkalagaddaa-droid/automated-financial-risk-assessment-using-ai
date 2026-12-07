"""Score a single applicant and return a risk category."""
import joblib
import pandas as pd

MODEL_PATH = "risk_model.joblib"


def risk_category(prob: float) -> str:
    if prob < 0.30:
        return "LOW"
    if prob < 0.60:
        return "MEDIUM"
    return "HIGH"


def assess(applicant: dict, model_path: str = MODEL_PATH) -> dict:
    bundle = joblib.load(model_path)
    applicant = dict(applicant)
    applicant.setdefault("debt_to_income", applicant["loan_amount"] / applicant["income"])
    row = pd.DataFrame([applicant])[bundle["features"]]
    prob = float(bundle["model"].predict_proba(row)[0, 1])
    return {
        "default_probability": round(prob, 4),
        "risk_score": round(prob * 100, 1),
        "risk_category": risk_category(prob),
    }


if __name__ == "__main__":
    sample = {
        "age": 35,
        "income": 600000,
        "loan_amount": 450000,
        "credit_score": 640,
        "employment_years": 5,
        "num_open_accounts": 6,
        "num_late_payments": 2,
        "credit_utilization": 0.55,
    }
    print("Applicant:", sample)
    print("Result:   ", assess(sample))
