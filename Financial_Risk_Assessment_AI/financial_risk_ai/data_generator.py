"""Generate a synthetic loan/credit dataset for financial risk assessment.

Replace this with a real dataset (e.g. the Kaggle "Give Me Some Credit" or
German Credit data) by saving a CSV with the same columns plus a
`default` target column (1 = defaulted, 0 = repaid).
"""
import numpy as np
import pandas as pd


def generate_data(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 70, n_samples)
    income = rng.lognormal(mean=10.8, sigma=0.5, size=n_samples).round(0)  # yearly income
    loan_amount = rng.lognormal(mean=9.5, sigma=0.7, size=n_samples).round(0)
    credit_score = np.clip(rng.normal(680, 80, n_samples), 300, 850).round(0)
    employment_years = np.clip(rng.normal(7, 5, n_samples), 0, 40).round(1)
    num_open_accounts = rng.integers(1, 15, n_samples)
    num_late_payments = rng.poisson(1.0, n_samples)
    credit_utilization = np.clip(rng.beta(2, 3, n_samples), 0, 1).round(3)

    debt_to_income = (loan_amount / income).round(3)

    # Hidden risk function used to create the target label
    z = (
        -1.0
        + 3.0 * debt_to_income
        + 2.0 * credit_utilization
        + 0.45 * num_late_payments
        - 0.012 * (credit_score - 600)
        - 0.05 * employment_years
        + rng.normal(0, 0.6, n_samples)
    )
    prob = 1 / (1 + np.exp(-z))
    default = (rng.random(n_samples) < prob).astype(int)

    return pd.DataFrame(
        {
            "age": age,
            "income": income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "employment_years": employment_years,
            "num_open_accounts": num_open_accounts,
            "num_late_payments": num_late_payments,
            "credit_utilization": credit_utilization,
            "debt_to_income": debt_to_income,
            "default": default,
        }
    )


if __name__ == "__main__":
    df = generate_data()
    df.to_csv("financial_data.csv", index=False)
    print(f"Saved financial_data.csv with {len(df)} rows. Default rate: {df['default'].mean():.1%}")
