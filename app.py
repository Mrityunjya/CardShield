from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.explainability import FraudExplainer


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CardShield | Fraud Detection",
    page_icon="🛡️",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"


# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():
    required_files = [
        "preprocessor.joblib",
        "xgboost_model.joblib",
        "anomaly_model.joblib",
        "hybrid_model.joblib"
    ]

    missing = [
        name for name in required_files
        if not (MODEL_DIR / name).exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing)
            + ". Run python -m src.train first."
        )

    preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
    xgb_model = joblib.load(MODEL_DIR / "xgboost_model.joblib")
    hybrid_model = joblib.load(MODEL_DIR / "hybrid_model.joblib")

    return preprocessor, xgb_model, hybrid_model


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.title("🛡️ CardShield")
st.subheader("Hybrid Credit Card Fraud Detection")
st.caption(
    "AI-powered transaction risk monitoring using "
    "XGBoost, Isolation Forest, SMOTE and SHAP."
)

st.divider()


# --------------------------------------------------
# MODEL INITIALIZATION
# --------------------------------------------------

try:
    preprocessor, xgb_model, hybrid_model = load_models()
except Exception as error:
    st.error(str(error))
    st.stop()


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

st.sidebar.header("Risk Settings")

risk_threshold = st.sidebar.slider(
    "High-risk threshold",
    min_value=0,
    max_value=100,
    value=50
)

st.sidebar.caption(
    "Transactions at or above this score are flagged for review."
)

st.sidebar.info(
    "Risk scores are ranking scores, not calibrated fraud probabilities."
)


# --------------------------------------------------
# CSV UPLOAD
# --------------------------------------------------

st.header("Transaction Analysis")

uploaded_file = st.file_uploader(
    "Upload transaction CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info(
        "Upload a CSV containing the same input features used "
        "during model training. The Class column is optional."
    )
    st.stop()


# --------------------------------------------------
# READ AND VALIDATE DATA
# --------------------------------------------------

try:
    transactions = pd.read_csv(uploaded_file)

    if transactions.empty:
        st.error("The uploaded CSV is empty.")
        st.stop()

    actual_labels = None

    if "Class" in transactions.columns:
        actual_labels = transactions["Class"].copy()
        features = transactions.drop(columns=["Class"])
    else:
        features = transactions.copy()

    if actual_labels is not None:
        if actual_labels.isnull().any():
            st.error("The Class column contains missing values.")
            st.stop()

        if not set(actual_labels.unique()).issubset({0, 1}):
            st.error("Class must contain only 0 and 1.")
            st.stop()

    expected_features = list(preprocessor.feature_names_in_)
    missing_features = [
        column for column in expected_features
        if column not in features.columns
    ]

    extra_features = [
        column for column in features.columns
        if column not in expected_features
    ]

    if missing_features:
        st.error(
            "Missing required features: "
            + ", ".join(missing_features)
        )
        st.stop()

    if extra_features:
        st.warning(
            "Extra columns will be ignored: "
            + ", ".join(extra_features)
        )

    features = features[expected_features]

    if features.isnull().values.any():
        st.error("Input features contain missing values.")
        st.stop()

    if not all(
        pd.api.types.is_numeric_dtype(features[column])
        for column in features.columns
    ):
        st.error("All transaction features must be numeric.")
        st.stop()

except Exception as error:
    st.error(f"Could not process uploaded CSV: {error}")
    st.stop()


# --------------------------------------------------
# PREPROCESS TRANSACTIONS
# --------------------------------------------------

try:
    X_scaled = preprocessor.transform(features)

    hybrid_scores = hybrid_model.predict_scores(X_scaled)

    xgb_probabilities = xgb_model.predict_proba(X_scaled)[:, 1]

except Exception as error:
    st.error(f"Prediction failed: {error}")
    st.stop()


# --------------------------------------------------
# RISK CLASSIFICATION
# --------------------------------------------------

results = transactions.copy()

results["Fraud_Probability_XGBoost"] = xgb_probabilities
results["Hybrid_Risk_Score"] = hybrid_scores

results["Risk_Level"] = pd.cut(
    hybrid_scores,
    bins=[-float("inf"), 30, 60, float("inf")],
    labels=["Low", "Medium", "High"]
)

results["Flagged_For_Review"] = (
    hybrid_scores >= risk_threshold
)

results["Model_Prediction"] = (
    hybrid_scores >= risk_threshold
).astype(int)


# --------------------------------------------------
# DASHBOARD METRICS
# --------------------------------------------------

st.subheader("Transaction Risk Overview")

total_transactions = len(results)
high_risk_transactions = int(
    results["Flagged_For_Review"].sum()
)

average_risk = results["Hybrid_Risk_Score"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Transactions", f"{total_transactions:,}")
col2.metric("Flagged for Review", f"{high_risk_transactions:,}")
col3.metric("Average Risk Score", f"{average_risk:.2f}/100")
col4.metric(
    "High-Risk Percentage",
    f"{high_risk_transactions / total_transactions * 100:.2f}%"
)


# --------------------------------------------------
# RISK DISTRIBUTION
# --------------------------------------------------

st.divider()
st.subheader("Risk Distribution")

risk_counts = (
    results["Risk_Level"]
    .value_counts()
    .reindex(["Low", "Medium", "High"], fill_value=0)
)

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.write("Transactions by Risk Level")
    st.bar_chart(risk_counts)

with chart_col2:
    st.write("Hybrid Risk Score Distribution")
    st.bar_chart(
        results["Hybrid_Risk_Score"].value_counts(
            bins=10, sort=False
        ).sort_index()
    )


# --------------------------------------------------
# EVALUATION WHEN LABELS ARE AVAILABLE
# --------------------------------------------------

if actual_labels is not None:
    st.divider()
    st.subheader("Model Evaluation")

    y_true = actual_labels.astype(int)
    y_pred = results["Model_Prediction"]
    y_scores = results["Hybrid_Risk_Score"]

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Precision",
        f"{precision_score(y_true, y_pred, zero_division=0):.4f}"
    )

    metric2.metric(
        "Recall",
        f"{recall_score(y_true, y_pred, zero_division=0):.4f}"
    )

    metric3.metric(
        "F1 Score",
        f"{f1_score(y_true, y_pred, zero_division=0):.4f}"
    )

    metric4.metric(
        "PR-AUC",
        f"{average_precision_score(y_true, y_scores):.4f}"
    )

    st.write("Confusion Matrix")

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual Legitimate", "Actual Fraud"],
        columns=["Predicted Legitimate", "Predicted Fraud"]
    )

    st.dataframe(matrix_df, use_container_width=True)

    with st.expander("Classification Report"):
        report = classification_report(
            y_true,
            y_pred,
            output_dict=True,
            zero_division=0
        )

        st.dataframe(
            pd.DataFrame(report).transpose(),
            use_container_width=True
        )


# --------------------------------------------------
# TRANSACTION TABLE
# --------------------------------------------------

st.divider()
st.subheader("Transaction Risk Details")

st.dataframe(
    results.sort_values(
        "Hybrid_Risk_Score",
        ascending=False
    ),
    use_container_width=True
)


# --------------------------------------------------
# SHAP EXPLAINABILITY
# --------------------------------------------------

st.divider()
st.subheader("Why Was This Transaction Flagged?")

candidate_indices = results.index[
    results["Flagged_For_Review"]
].tolist()

if not candidate_indices:
    candidate_indices = results["Hybrid_Risk_Score"].nlargest(
        min(5, len(results))
    ).index.tolist()

selected_index = st.selectbox(
    "Select a transaction to explain",
    candidate_indices,
    format_func=lambda index: (
        f"Transaction {index} — "
        f"Risk Score: {results.loc[index, 'Hybrid_Risk_Score']:.2f}"
    )
)

if st.button("Generate SHAP Explanation"):
    try:
        explainer = FraudExplainer(xgb_model)

        position = results.index.get_loc(selected_index)
        shap_values = explainer.explain(
            X_scaled[position:position + 1]
        )[0]

        explanation_df = pd.DataFrame({
            "Feature": expected_features,
            "SHAP Value": shap_values
        })

        explanation_df["Absolute Impact"] = (
            explanation_df["SHAP Value"].abs()
        )

        explanation_df = explanation_df.sort_values(
            "Absolute Impact",
            ascending=False
        ).head(10)

        st.write(
            "Top features influencing the XGBoost fraud prediction. "
            "This explains the supervised model component, "
            "not the complete hybrid score."
        )

        st.dataframe(
            explanation_df[["Feature", "SHAP Value"]],
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        plot_data = explanation_df.sort_values(
            "SHAP Value",
            ascending=True
        )

        ax.barh(
            plot_data["Feature"],
            plot_data["SHAP Value"]
        )

        ax.set_xlabel("SHAP Value")
        ax.set_title("Top Feature Contributions")

        st.pyplot(fig)
        plt.close(fig)

    except Exception as error:
        st.error(f"SHAP explanation failed: {error}")


# --------------------------------------------------
# DOWNLOAD REPORT
# --------------------------------------------------

st.divider()
st.subheader("Export Risk Report")

csv_data = results.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Transaction Risk Report",
    data=csv_data,
    file_name="cardshield_risk_report.csv",
    mime="text/csv"
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "CardShield | Hybrid Credit Card Fraud Detection "
    "| Educational and decision-support prototype. "
    "Flagged transactions should be reviewed by a human."
)
