
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import SGDClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from drift_detectors import DriftDetectors
from hybrid_detector import HybridDriftDetector
from severity_engine import SeverityEngine
from adaptation_engine import AdaptationEngine


def run_adaptive_monitoring(df, target_column, trained_pipeline):

    # 1. Validate input

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    if target_column not in df.columns:
        raise ValueError("Target column not found.")

    if trained_pipeline is None:
        raise ValueError("Trained pipeline is missing.")

    df = df.dropna(subset=[target_column]).reset_index(drop=True)

    X = df.drop(columns=[target_column])
    y = df[target_column]

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    if len(np.unique(y_encoded)) != 2:
        raise ValueError(
            "Only binary classification is supported."
        )

    # 2. Split dataset

    initial_size = int(len(df) * 0.60)

    if initial_size < 100:
        raise ValueError("Insufficient training records.")

    X_initial = X.iloc[:initial_size]
    y_initial = y_encoded[:initial_size]

    X_monitor = X.iloc[initial_size:]
    y_monitor = y_encoded[initial_size:]

    # 3. Preprocessing

    preprocessor = clone(
        trained_pipeline.named_steps["preprocessor"]
    )

    initial_X = preprocessor.fit_transform(X_initial)

    if hasattr(initial_X, "toarray"):
        initial_X = initial_X.toarray()

    initial_X = np.asarray(initial_X)

    # 4. Initial model training

    adaptive_model = SGDClassifier(
        loss="log_loss",
        random_state=42,
        learning_rate="optimal"
    )

    adaptive_model.partial_fit(
        initial_X,
        y_initial,
        classes=np.array([0, 1])
    )

    # 5. Initialize components

    drift_detectors = DriftDetectors()
    hybrid_detector = HybridDriftDetector()

    severity_engine = SeverityEngine()
    adaptation_engine = AdaptationEngine()

    history = []
    prediction_errors = []

    previous_alert = False

    # 6. Monitor incoming records

    for i in range(len(X_monitor)):

        current_X = preprocessor.transform(
            X_monitor.iloc[[i]]
        )

        if hasattr(current_X, "toarray"):
            current_X = current_X.toarray()

        current_X = np.asarray(current_X)

        actual = int(y_monitor[i])

        prediction = int(
            adaptive_model.predict(current_X)[0]
        )

        error = int(prediction != actual)

        prediction_errors.append(error)

        error_rate = float(
            np.mean(prediction_errors[-100:])
        )

        # 7. Individual detectors

        detector_signals = drift_detectors.update(error)

        # 8. Hybrid detection

        hybrid_result = hybrid_detector.update(
            detector_signals
        )

        hybrid_score = hybrid_result["hybrid_score"]
        threshold = hybrid_result["threshold"]

        drift_detected = bool(
            hybrid_result["drift_detected"]
        )

        severity_level = "Not calibrated"
        recommendation = "Continue monitoring"
        adaptation_action = "None"

        # 9. Severity estimation

        if drift_detected and not previous_alert:

            severity_result = severity_engine.estimate_severity(
                hybrid_score=hybrid_score,
                threshold=threshold,
                error_rate=error_rate
            )

            # Support the severity engine's returned field names.
            raw_severity = severity_result.get(
                "severity_level",
                severity_result.get("level", "Low")
            )

            if isinstance(raw_severity, str):
                severity_level = raw_severity
            else:
                severity_level = str(raw_severity)

            recommendation = severity_result.get(
                "recommendation",
                "Review model adaptation"
            )

            if severity_level not in ["Low", "Medium", "High"]:
                severity_level = "Low"

            # 10. Prepare adaptation windows

            recent_start = max(0, i - 199)

            recent_window_X = preprocessor.transform(
                X_monitor.iloc[recent_start:i + 1]
            )

            if hasattr(recent_window_X, "toarray"):
                recent_window_X = recent_window_X.toarray()

            recent_window_X = np.asarray(recent_window_X)

            recent_window_y = y_monitor[
                recent_start:i + 1
            ]

            global_position = initial_size + i

            training_start = max(
                0,
                global_position - 999
            )

            training_window_X = preprocessor.transform(
                X.iloc[training_start:global_position + 1]
            )

            if hasattr(training_window_X, "toarray"):
                training_window_X = training_window_X.toarray()

            training_window_X = np.asarray(training_window_X)

            training_window_y = y_encoded[
                training_start:global_position + 1
            ]

            # 11. Apply adaptation
            # Argument order matches adaptation_engine.py.

            adaptive_model = adaptation_engine.adapt_model(
                adaptive_model,
                recent_window_X,
                recent_window_y,
                severity_level,
                training_window_X,
                training_window_y
            )

            action_names = {
                "Low": "Model Retained",
                "Medium": "Incremental Update",
                "High": "Full Retraining"
            }

            adaptation_action = action_names[severity_level]

        previous_alert = drift_detected

        # 12. Online learning

        adaptive_model.partial_fit(
            current_X,
            np.array([actual])
        )

        # 13. Save record

        history.append({
            "Record": initial_size + i + 1,
            "Actual": actual,
            "Prediction": prediction,
            "Prediction Error": error,
            "Error Rate": error_rate,
            "Hybrid Score": hybrid_score,
            "Drift Detected": drift_detected,
            "Severity": severity_level,
            "Recommendation": recommendation,
            "Adaptation Action": adaptation_action
        })

    # 14. Generate report

    history_df = pd.DataFrame(history)

    adaptation_events = int(
        history_df["Adaptation Action"].isin([
            "Incremental Update",
            "Full Retraining"
        ]).sum()
    )

    return {
        "history": history_df,
        "initial_training_records": initial_size,
        "monitored_records": len(history_df),
        "drift_alerts": int(
            history_df["Drift Detected"].sum()
        ),
        "adaptation_events": adaptation_events,
        "final_model": adaptive_model,
        "adaptation_history": pd.DataFrame(
            adaptation_engine.adaptation_history
        )
    }
