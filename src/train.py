import joblib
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
from src.hybrid_model import HybridFraudDetector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


def evaluate_model(y_true, predictions, scores, model_name):
    """Print classification metrics and confusion matrix."""

    print(f"\n========== {model_name} RESULTS ==========")

    print(
        "Precision:",
        round(precision_score(y_true, predictions, zero_division=0), 5)
    )

    print(
        "Recall:",
        round(recall_score(y_true, predictions, zero_division=0), 5)
    )

    print(
        "F1 Score:",
        round(f1_score(y_true, predictions, zero_division=0), 5)
    )

    print(
        "PR-AUC (Average Precision):",
        round(average_precision_score(y_true, scores), 5)
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))

    print("\nClassification Report:")
    print(classification_report(y_true, predictions, zero_division=0))


def train_model():
    """Train and evaluate the complete CardShield system."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset
    print("\n[1/7] Loading credit card dataset...")

    df = load_data()

    print("Dataset shape:", df.shape)
    print("Fraud transactions:", int(df["Class"].sum()))

    # 2. Preprocessing
    print("\n[2/7] Preparing dataset...")

    data = prepare_data(df)

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_train_original = data["X_train_original"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    X_test = data["X_test"]
    y_test = data["y_test"]

    print("Training samples after SMOTE:", len(y_train))
    print("Original training samples:", len(data["y_train_original"]))
    print("Validation samples:", len(y_val))
    print("Testing samples:", len(y_test))

    # 3. Train XGBoost
    print("\n[3/7] Training XGBoost classifier...")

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

    # 4. Train Isolation Forest
    print("\n[4/7] Training Isolation Forest...")

    anomaly_model = AnomalyDetector(
        contamination=0.002,
        random_state=42,
        n_estimators=200
    )

    # Use original training data, not SMOTE-generated samples.
    anomaly_model.fit(X_train_original)

    print("Isolation Forest training completed!")

    # 5. Build hybrid model
    print("\n[5/7] Building hybrid fraud detector...")

    hybrid_model = HybridFraudDetector(
        xgb_model=xgb_model,
        anomaly_model=anomaly_model,
        anomaly_weight=0.30
    )

    # Fit anomaly score normalization on validation data.
    hybrid_model.fit(X_val)

    print("Hybrid model initialized!")

    # 6. Evaluate models
    print("\n[6/7] Evaluating models...")

    # XGBoost validation evaluation
    val_probabilities = xgb_model.predict_proba(X_val)[:, 1]

    print(
        "\nXGBoost Validation PR-AUC:",
        round(average_precision_score(y_val, val_probabilities), 5)
    )

    # XGBoost test evaluation
    xgb_scores = xgb_model.predict_proba(X_test)[:, 1]
    xgb_predictions = (xgb_scores >= 0.5).astype(int)

    evaluate_model(
        y_test,
        xgb_predictions,
        xgb_scores,
        "XGBOOST"
    )

    # Hybrid test evaluation
    hybrid_scores = hybrid_model.predict_scores(X_test)
    hybrid_predictions = hybrid_model.predict(X_test, threshold=50)

    evaluate_model(
        y_test,
        hybrid_predictions,
        hybrid_scores,
        "HYBRID CARDShield"
    )

    # 7. Save models
    print("\n[7/7] Saving trained models...")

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

    joblib.dump(
        hybrid_model,
        MODEL_DIR / "hybrid_model.joblib"
    )

    print("\n===================================")
    print("CARDShield TRAINING COMPLETED!")
    print("===================================")
    print("Saved models in:", MODEL_DIR)


if __name__ == "__main__":
    train_model()
