# Automated Financial Risk Assessment Using AI

A simple, beginner-friendly machine learning project that predicts the
probability that a loan applicant will default and classifies them as
**LOW / MEDIUM / HIGH** risk.

## Project Structure

| File | Purpose |
|------|---------|
| `data_generator.py` | Creates a synthetic financial dataset (`financial_data.csv`) |
| `train_model.py` | Trains Logistic Regression, Random Forest, Gradient Boosting; picks the best by ROC-AUC; saves `risk_model.joblib` and `evaluation.png` |
| `risk_predict.py` | Scores one applicant and returns probability, score and category |
| `app.py` | Streamlit web interface |
| `requirements.txt` | Dependencies |

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python data_generator.py     # 1. create dataset
python train_model.py        # 2. train + evaluate
python risk_predict.py       # 3. test a sample applicant
streamlit run app.py         # 4. launch web app
```

## How It Works

1. **Data**: applicant features (age, income, loan amount, credit score, employment years,
   open accounts, late payments, credit utilization, debt-to-income).
2. **Model**: several classifiers are compared; the best ROC-AUC is saved.
3. **Risk bands**: probability < 30% = LOW, 30-60% = MEDIUM, >= 60% = HIGH.

## Using Real Data

Put your own `financial_data.csv` in this folder with the same feature columns and a
binary `default` column, then re-run `python train_model.py`.

## Ideas for Extension

- Add SHAP explainability, XGBoost, or hyperparameter tuning
- Handle class imbalance (SMOTE / class weights)
- Add stock/market volatility risk with time-series models

*Disclaimer: educational project using synthetic data, not for real lending decisions.*
