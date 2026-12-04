# CardShield – Hybrid Credit Card Fraud Detection

A machine learning-based fraud detection system that combines supervised classification and unsupervised anomaly detection to identify suspicious credit card transactions and generate transaction-level risk scores.

## Overview

CardShield integrates **XGBoost** and **Isolation Forest** to detect fraudulent transactions using complementary machine learning approaches. It addresses severe class imbalance through SMOTE, provides model interpretability using SHAP, and offers an interactive Streamlit dashboard for fraud risk monitoring.

## Key Features

- **Hybrid Detection:** Combines XGBoost classification with Isolation Forest anomaly detection.
- **Imbalanced Data Handling:** Applies SMOTE to address class imbalance.
- **Risk Scoring:** Combines supervised and unsupervised model outputs to assess transaction risk.
- **Explainable AI:** Uses SHAP to interpret model predictions and feature contributions.
- **Performance Evaluation:** Evaluates models using Precision, Recall, F1-score, PR-AUC, and Confusion Matrix.
- **Interactive Dashboard:** Visualizes fraud predictions and transaction risk insights using Streamlit.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | XGBoost, Scikit-learn |
| Anomaly Detection | Isolation Forest |
| Data Processing | Pandas, NumPy |
| Imbalanced Learning | SMOTE, Imbalanced-learn |
| Explainable AI | SHAP |
| Visualization | Matplotlib, Seaborn |
| Dashboard | Streamlit |

## System Architecture

1. **Data Processing:** Load, clean, and preprocess transaction data.
2. **Class Imbalance Handling:** Apply SMOTE to improve fraud detection learning.
3. **Supervised Learning:** Train XGBoost to classify fraudulent and legitimate transactions.
4. **Anomaly Detection:** Use Isolation Forest to identify unusual transaction patterns.
5. **Hybrid Prediction:** Combine model outputs to generate transaction-level fraud risk scores.
6. **Explainability:** Apply SHAP to understand feature contributions.
7. **Visualization:** Display predictions and fraud monitoring insights through Streamlit.

## Evaluation Metrics

The system is evaluated using:

- Precision
- Recall
- F1-score
- Precision-Recall AUC (PR-AUC)
- Confusion Matrix

These metrics help assess fraud detection effectiveness, particularly under severe class imbalance.

## Project Structure

```text
CardShield/
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── models/
│   └── README.md
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── anomaly_detection.py
│   ├── hybrid_model.py
│   └── explainability.py
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

*Adjust the structure to match your actual repository files.*

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/your-username/CardShield.git
cd CardShield
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

**3. Activate the environment**

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## Dataset

This project uses credit card transaction data containing legitimate and fraudulent transactions.

Place the dataset in the appropriate data directory before running the training pipeline.

Ensure that sensitive or restricted datasets are not committed to the repository.

## Future Enhancements

- Real-time transaction fraud detection.
- REST API integration using FastAPI.
- Experiment tracking and model versioning with MLflow.
- Containerized deployment using Docker.
- Model performance monitoring and drift detection.

