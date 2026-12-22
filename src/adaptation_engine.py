
import numpy as np
from sklearn.linear_model import SGDClassifier


class AdaptationEngine:

    def __init__(self):
        self.adaptation_history = []

    def select_strategy(self, severity_level):

        if severity_level == "Low":
            return "RETAIN"

        if severity_level == "Medium":
            return "INCREMENTAL_UPDATE"

        if severity_level == "High":
            return "FULL_RETRAINING"

        return "RETAIN"

    def adapt_model(
        self,
        model,
        recent_X,
        recent_y,
        severity_level,
        training_window_X,
        training_window_y
    ):

        # Ensure severity is a valid string
        severity_level = str(severity_level).strip()

        if severity_level not in ["Low", "Medium", "High"]:
            severity_level = "Low"

        recent_X = np.asarray(recent_X)
        recent_y = np.asarray(recent_y)

        training_window_X = np.asarray(training_window_X)
        training_window_y = np.asarray(training_window_y)

        strategy = self.select_strategy(severity_level)

        adapted_model = model

        if strategy == "RETAIN":

            action = "Model Retained"

        elif strategy == "INCREMENTAL_UPDATE":

            if len(recent_X) > 0:
                adapted_model.partial_fit(
                    recent_X,
                    recent_y
                )

            action = "Incremental Update"

        elif strategy == "FULL_RETRAINING":

            if len(training_window_X) == 0:
                raise ValueError("Training data is empty.")

            adapted_model = SGDClassifier(
                loss="log_loss",
                random_state=42,
                learning_rate="optimal"
            )

            adapted_model.partial_fit(
                training_window_X,
                training_window_y,
                classes=np.array([0, 1])
            )

            action = "Full Retraining"

        self.adaptation_history.append({
            "Severity": severity_level,
            "Strategy": strategy,
            "Action": action
        })

        return adapted_model
