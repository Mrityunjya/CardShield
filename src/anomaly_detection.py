import numpy as np
from sklearn.ensemble import IsolationForest


class AnomalyDetector:
    """Isolation Forest model for detecting unusual transactions."""

    def __init__(
        self,
        contamination=0.002,
        random_state=42,
        n_estimators=200
    ):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )

    def fit(self, X):
        """
        Train on original training data.

        Do not train this model on SMOTE-generated samples.
        """
        self.model.fit(X)
        return self

    def predict(self, X):
        """
        Return anomaly labels:
        -1 = anomaly
         1 = normal
        """
        return self.model.predict(X)

    def anomaly_scores(self, X):
        """
        Return anomaly scores where higher means more anomalous.
        """
        return -self.model.score_samples(X)

    def fit_predict(self, X):
        """Fit the model and return anomaly predictions."""
        return self.fit(X).predict(X)


if __name__ == "__main__":
    # Small synthetic test to verify the implementation.
    from sklearn.datasets import make_blobs

    X, _ = make_blobs(
        n_samples=500,
        centers=1,
        n_features=5,
        random_state=42
    )

    detector = AnomalyDetector(contamination=0.02)
    detector.fit(X)

    predictions = detector.predict(X)
    scores = detector.anomaly_scores(X)

    print("CardShield Isolation Forest test successful!")
    print("Normal transactions:", np.sum(predictions == 1))
    print("Anomalies detected:", np.sum(predictions == -1))
    print("Sample anomaly scores:", scores[:5])
