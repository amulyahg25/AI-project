import os
import joblib

from sklearn.ensemble import IsolationForest

from .feature_engineering import (
    ML_FEATURES,
    build_feature_dataframe,
    validate_features
)


class AnomalyModelManager:

    def __init__(self, model_path):

        self.model_path = model_path
        self.model = None

    def train(self, observations):

        df = build_feature_dataframe(observations)

        if not validate_features(df):
            raise ValueError(
                "Invalid training data"
            )

        if len(df) < 60:
            raise ValueError(
                "At least 60 observations are required"
            )

        model = IsolationForest(
            n_estimators=200,
            contamination=0.02,
            random_state=42
        )

        model.fit(df)

        self.model = model

        directory = os.path.dirname(self.model_path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        joblib.dump(
            {
                "model": model,
                "features": ML_FEATURES
            },
            self.model_path
        )

        return {
            "status": "trained",
            "samples": len(df),
            "features": ML_FEATURES
        }

    def load(self):

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        artifact = joblib.load(self.model_path)

        if artifact["features"] != ML_FEATURES:
            raise ValueError(
                "Model feature schema mismatch"
            )

        self.model = artifact["model"]

        return True

    def predict(self, observation):

        if self.model is None:
            raise RuntimeError(
                "Model is not loaded"
            )

        df = build_feature_dataframe(
            [observation]
        )

        if not validate_features(df):
            raise ValueError(
                "Invalid observation"
            )

        prediction = self.model.predict(df)[0]

        score = self.model.decision_function(df)[0]

        return {
            "is_anomaly": prediction == -1,
            "prediction": int(prediction),
            "score": float(score)
        }
