from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
TARGET_COLUMN = "Class"


def load_data(data_path=DATA_PATH):
    """Load and validate the credit card fraud dataset."""
    df = pd.read_csv(data_path)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    if df.isnull().values.any():
        raise ValueError("Dataset contains missing values.")

    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Target column must contain only 0 and 1.")

    return df


def split_features_target(df):
    """Separate input features and fraud labels."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    return X, y


def build_preprocessor(X):
    """Create a scaler for numerical transaction features."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()

    if len(numeric_features) != len(X.columns):
        raise ValueError("All input features must be numeric.")

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features)
        ],
        remainder="drop"
    )


def prepare_data(
    df,
    test_size=0.20,
    validation_size=0.20,
    random_state=42,
    apply_smote=True
):
    """
    Split data into train, validation and test sets.

    Fit preprocessing on training data only.
    Apply SMOTE to training data only.
    """
    X, y = split_features_target(df)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=test_size + validation_size,
        stratify=y,
        random_state=random_state
    )

    relative_validation_size = validation_size / (
        test_size + validation_size
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_validation_size,
        stratify=y_temp,
        random_state=random_state
    )

    preprocessor = build_preprocessor(X_train)

    X_train_scaled = preprocessor.fit_transform(X_train)
    X_val_scaled = preprocessor.transform(X_val)
    X_test_scaled = preprocessor.transform(X_test)

    if apply_smote:
        smote = SMOTE(random_state=random_state)
        X_train_balanced, y_train_balanced = smote.fit_resample(
            X_train_scaled,
            y_train
        )
    else:
        X_train_balanced = X_train_scaled
        y_train_balanced = y_train

    return {
        "X_train": X_train_balanced,
        "y_train": y_train_balanced,
        "X_train_original": X_train_scaled,
        "y_train_original": y_train,
        "X_val": X_val_scaled,
        "y_val": y_val,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "preprocessor": preprocessor
    }


if __name__ == "__main__":
    dataset = load_data()
    data = prepare_data(dataset)

    print("CardShield preprocessing completed!")
    print("Training samples after SMOTE:", len(data["y_train"]))
    print("Original training samples:", len(data["y_train_original"]))
    print("Validation samples:", len(data["y_val"]))
    print("Testing samples:", len(data["y_test"]))
