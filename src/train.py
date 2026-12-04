import joblib
import numpy as np

from pathlib import Path
from xgboost import XGBClassifier

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing import load_data, prepare_data
from src.anomaly_detection import AnomalyDetector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


def train_model():
    """Train and evaluate CardShield fraud detection models."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading credit card dataset...")
    df = load_data()

    print("Preparing training, validation and test data...")
    data = prepare_data(df)

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_train_original = data["X_train_original"]
    X_val = data["X_val"]
    y_val = data["y_val"]

    X_test = data["X_test"]
    y_test = data["y_test"]

    print("\nTraining XGBoost classifier...")

    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    xgb_model.fit(X_train, y_train)

    print("XGBoost training completed!")

    print("\nTraining Isolation Forest...")
    anomaly_model = AnomalyDetector(contamination=0.002)
    anomaly_model.fit(X_train_original)

    print("Isolation Forest training completed!")

    print("\nEvaluating XGBoost on validation data...")
    val_probabilities = xgb_model.predict_proba(X_val)[:, 1]

    print(
        "Validation Average Precision:",
        round(average_precision_score(y_val, val_probabilities), 5)
    )

    print("\nEvaluating XGBoost on test data...")
    test_probabilities = xgb_model.predict_proba(X_test)[:, 1]

    # Initial classification threshold.
    # We will tune this using validation data in a later step.
    threshold = 0.5
    test_predictions = (test_probabilities >= threshold).astype(int)

    print("\n========== CARDShield RESULTS ==========")
    print("Precision:", round(precision_score(
        y_test, test_predictions, zero_division=0
    ), 5))

    print("Recall:", round(recall_score(
        y_test, test_predictions, zero_division=0
    ), 5))

    print("F1 Score:", round(f1_score(
        y_test, test_predictions, zero_division=0
    ), 5))

    print("PR-AUC (Average Precision):", round(
        average_precision_score(y_test, test_probabilities), 5
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test, test_predictions, zero_division=0
    ))

    print("\nSaving trained models...")

    joblib.dump(
        data["preprocessor"],
        MODEL_DIR / "preprocessor.joblib"
    )

    joblib.dump(
        xgb_model,
        MODEL_DIR / "xgboost_model.joblib"
    )

    joblib.dump(
        anomaly_model,
        MODEL_DIR / "anomaly_model.joblib"
    )

    print("\nCardShield training completed successfully!")
    print("Models saved in:", MODEL_DIR)


if __name__ == "__main__":
    train_model()
