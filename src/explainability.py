import numpy as np
import shap


class FraudExplainer:
    """
    Explain XGBoost fraud predictions using SHAP.
    """

    def __init__(self, model):
        self.model = model
        self.explainer = shap.TreeExplainer(model)

    def explain(self, X):
        """
        Calculate SHAP values for supplied transactions.
        """
        shap_values = self.explainer.shap_values(X)

        # Handle binary classification output formats.
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]

        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, -1]

        return shap_values

    def feature_importance(self, X, feature_names=None):
        """
        Return features ranked by mean absolute SHAP value.
        """
        shap_values = self.explain(X)

        importance = np.abs(shap_values).mean(axis=0)

        if feature_names is None:
            feature_names = [
                f"Feature_{i}" for i in range(len(importance))
            ]

        results = sorted(
            zip(feature_names, importance),
            key=lambda item: item[1],
            reverse=True
        )

        return results

    def explain_transaction(self, X, feature_names=None):
        """
        Explain an individual transaction.
        """
        if len(X) != 1:
            raise ValueError(
                "Provide exactly one transaction for this method."
            )

        shap_values = self.explain(X)[0]

        if feature_names is None:
            feature_names = [
                f"Feature_{i}" for i in range(len(shap_values))
            ]

        explanation = sorted(
            zip(feature_names, shap_values),
            key=lambda item: abs(item[1]),
            reverse=True
        )

        return explanation


if __name__ == "__main__":
    print("CardShield SHAP explainability module loaded successfully!")
