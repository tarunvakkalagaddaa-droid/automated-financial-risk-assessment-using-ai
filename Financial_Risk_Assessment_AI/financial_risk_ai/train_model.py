"""Train and evaluate ML models for financial risk (default) prediction."""
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_generator import generate_data

DATA_PATH = "financial_data.csv"
MODEL_PATH = "risk_model.joblib"
TARGET = "default"


def load_data() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    df = generate_data()
    df.to_csv(DATA_PATH, index=False)
    return df


def main():
    df = load_data()
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    best_name, best_model, best_auc = None, None, 0.0
    for name, model in models.items():
        model.fit(X_train, y_train)
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        print(f"{name:22s} ROC-AUC = {auc:.4f}")
        if auc > best_auc:
            best_name, best_model, best_auc = name, model, auc

    print(f"\nBest model: {best_name} (ROC-AUC {best_auc:.4f})\n")
    preds = best_model.predict(X_test)
    print(classification_report(y_test, preds, target_names=["Repaid", "Default"]))

    # Plots
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=ax[0])
    ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax[1])
    ax[0].set_title("ROC Curve")
    ax[1].set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("evaluation.png", dpi=120)

    joblib.dump({"model": best_model, "features": list(X.columns), "name": best_name}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH} and plots to evaluation.png")


if __name__ == "__main__":
    main()
