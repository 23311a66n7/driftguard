
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# Connect existing DriftGuard algorithms
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from drift_detectors import DriftDetectors
from hybrid_detector import HybridDriftDetector
from severity_engine import SeverityEngine


def run_drift_detection(df, target_column, model):

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    if target_column not in df.columns:
        raise ValueError("Target column not found.")

    if model is None:
        raise ValueError("Train a model before drift detection.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Convert target labels to numeric error-independent values
    predictions = model.predict(X)

    detectors = DriftDetectors()

    hybrid = HybridDriftDetector(
        calibration_size=100
    )

    severity_engine = SeverityEngine()

    records = []
    recent_errors = []

    for index in range(len(X)):

        actual = y.iloc[index]
        predicted = predictions[index]

        error = int(predicted != actual)

        recent_errors.append(error)

        if len(recent_errors) > 100:
            recent_errors.pop(0)

        error_rate = float(np.mean(recent_errors))

        # Individual detector signals
        signals = detectors.update(error)

        # Hybrid detection
        hybrid_result = hybrid.update(signals)

        severity_result = {
            "severity_score": 0.0,
            "severity_level": "Not calibrated",
            "recommendation": "Continue monitoring"
        }

        if hybrid_result["drift_detected"]:

            severity_result = severity_engine.estimate_severity(
                hybrid_score=hybrid_result["hybrid_score"],
                threshold=hybrid_result["threshold"],
                error_rate=error_rate
            )

        records.append({
            "Record": index + 1,
            "Actual": actual,
            "Prediction": predicted,
            "Prediction Error": error,
            "Error Rate": round(error_rate, 4),
            "ADWIN": signals["ADWIN"],
            "Page-Hinkley": signals["Page_Hinkley"],
            "DDM": signals["DDM"],
            "Hybrid Score": hybrid_result["hybrid_score"],
            "Threshold": hybrid_result["threshold"],
            "Drift Detected": hybrid_result["drift_detected"],
            "Warning": hybrid_result["warning_detected"],
            "Severity": severity_result["severity_level"],
            "Recommendation": severity_result["recommendation"]
        })

    monitoring_df = pd.DataFrame(records)

    return {
        "monitoring": monitoring_df,
        "total_records": len(monitoring_df),
        "drift_alerts": int(
            monitoring_df["Drift Detected"].sum()
        ),
        "warning_count": int(
            monitoring_df["Warning"].sum()
        ),
        "severity_history": severity_engine.severity_history,
        "detector_activity": hybrid.detector_activity,
        "final_weights": hybrid.weights
    }
