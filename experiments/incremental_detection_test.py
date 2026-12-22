
import os
import sys
import time
from collections import deque

import numpy as np
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from src.drift_detectors import DriftDetectors
from src.hybrid_detector import HybridDriftDetector


SEEDS = [21, 42, 63, 84, 105]

INITIAL_SIZE = 1000
BASELINE_END = 2500
DRIFT_ONSET = 3000
WINDOW_SIZE = 100


class IncrementalDriftDetector:

    def __init__(self):
        self.baseline_errors = []
        self.recent_errors = deque(maxlen=WINDOW_SIZE)

        self.baseline_rate = None
        self.threshold = None

        self.consecutive_warnings = 0
        self.persistence_required = 3

        self.drift_detected = False
        self.calibrated = False

    def update(self, error, record):

        # Collect a stable pre-drift reference period.
        if INITIAL_SIZE <= record < BASELINE_END:

            self.baseline_errors.append(error)

            if record == BASELINE_END - 1:

                self.baseline_rate = float(
                    np.mean(self.baseline_errors)
                )

                standard_error = np.sqrt(
                    max(
                        self.baseline_rate
                        * (1 - self.baseline_rate),
                        0.0001
                    ) / WINDOW_SIZE
                )

                self.threshold = (
                    self.baseline_rate
                    + max(0.025, 2.5 * standard_error)
                )

                self.calibrated = True

            return {
                "drift_detected": False,
                "recent_error_rate": None,
                "baseline_error_rate": self.baseline_rate,
                "threshold": self.threshold
            }

        if not self.calibrated:
            return {
                "drift_detected": False,
                "recent_error_rate": None,
                "baseline_error_rate": None,
                "threshold": None
            }

        self.recent_errors.append(error)

        if len(self.recent_errors) < WINDOW_SIZE:
            return {
                "drift_detected": False,
                "recent_error_rate": None,
                "baseline_error_rate": self.baseline_rate,
                "threshold": self.threshold
            }

        recent_rate = float(
            np.mean(self.recent_errors)
        )

        warning = recent_rate > self.threshold

        if warning:
            self.consecutive_warnings += 1
        else:
            self.consecutive_warnings = 0

        self.drift_detected = (
            self.consecutive_warnings
            >= self.persistence_required
        )

        result = {
            "drift_detected": self.drift_detected,
            "recent_error_rate": recent_rate,
            "baseline_error_rate": self.baseline_rate,
            "threshold": self.threshold
        }

        # Reset persistence after an alert so a sustained
        # change does not create an alert at every record.
        if self.drift_detected:
            self.consecutive_warnings = 0

        return result


def evaluate_seed(seed):

    print("\n" + "=" * 65)
    print("INCREMENTAL DRIFT TEST | SEED:", seed)
    print("=" * 65)

    filepath = os.path.join(
        PROJECT_ROOT,
        "data",
        "raw",
        "scenarios",
        f"seed_{seed}",
        "incremental_drift_dataset.csv"
    )

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found: {filepath}"
        )

    data = pd.read_csv(filepath)

    X = data.drop(
        columns=["target", "true_drift"]
    ).values

    y = data["target"].values

    model = SGDClassifier(
        loss="log_loss",
        random_state=seed,
        learning_rate="optimal"
    )

    model.partial_fit(
        X[:INITIAL_SIZE],
        y[:INITIAL_SIZE],
        classes=np.array([0, 1])
    )

    detectors = DriftDetectors()
    hybrid = HybridDriftDetector()
    incremental_detector = IncrementalDriftDetector()

    detector_names = [
        "ADWIN",
        "Page_Hinkley",
        "DDM",
        "DriftGuard_Hybrid",
        "DriftGuard_Incremental"
    ]

    events = {
        name: [] for name in detector_names
    }

    previous = {
        name: False for name in detector_names
    }

    actual = []
    predicted = []
    monitoring_rows = []

    start_time = time.time()

    for record in range(INITIAL_SIZE, len(data)):

        current_X = X[record].reshape(1, -1)
        current_y = int(y[record])

        # Predict before updating the model.
        prediction = int(
            model.predict(current_X)[0]
        )

        error = int(prediction != current_y)

        actual.append(current_y)
        predicted.append(prediction)

        signals = detectors.update(error)

        hybrid_result = hybrid.update(signals)

        incremental_result = incremental_detector.update(
            error,
            record
        )

        current_signals = {
            "ADWIN": bool(signals["ADWIN"]),
            "Page_Hinkley": bool(signals["Page_Hinkley"]),
            "DDM": bool(signals["DDM"]),
            "DriftGuard_Hybrid": bool(
                hybrid_result["drift_detected"]
            ),
            "DriftGuard_Incremental": bool(
                incremental_result["drift_detected"]
            )
        }

        for name in detector_names:

            current = current_signals[name]

            if current and not previous[name]:
                events[name].append(record)

            previous[name] = current

        monitoring_rows.append({
            "Record": record,
            "Error": error,
            "Recent_Error_Rate": (
                incremental_result["recent_error_rate"]
            ),
            "Baseline_Error_Rate": (
                incremental_result["baseline_error_rate"]
            ),
            "Adaptive_Threshold": (
                incremental_result["threshold"]
            ),
            "Incremental_Alert": (
                incremental_result["drift_detected"]
            ),
            "ADWIN_Alert": current_signals["ADWIN"],
            "Hybrid_Alert": current_signals[
                "DriftGuard_Hybrid"
            ]
        })

        # Update model only after prediction and detection.
        model.partial_fit(
            current_X,
            np.array([current_y])
        )

    runtime = time.time() - start_time

    accuracy = accuracy_score(actual, predicted)

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    results = []

    for name in detector_names:

        alerts = events[name]

        valid_alerts = [
            event for event in alerts
            if event >= DRIFT_ONSET
        ]

        first_detection = (
            min(valid_alerts)
            if valid_alerts else None
        )

        delay = (
            first_detection - DRIFT_ONSET
            if first_detection is not None else None
        )

        false_alarms = sum(
            event < DRIFT_ONSET
            for event in alerts
        )

        results.append({
            "Seed": seed,
            "Detector": name,
            "Total_Alerts": len(alerts),
            "False_Alarms": false_alarms,
            "Drift_Detected": (
                "Yes" if first_detection is not None
                else "No"
            ),
            "First_Detection": first_detection,
            "Detection_Delay": delay,
            "Accuracy": round(accuracy, 4),
            "F1_Score": round(f1, 4),
            "Runtime_Seconds": round(runtime, 4)
        })

    print(
        f"Accuracy: {accuracy:.4f} | "
        f"F1: {f1:.4f} | Runtime: {runtime:.2f}s"
    )

    return results, monitoring_rows


def main():

    print("=" * 65)
    print("DRIFTGUARD INCREMENTAL DETECTION IMPROVEMENT")
    print("=" * 65)

    all_results = []
    all_monitoring = []

    for seed in SEEDS:

        results, monitoring = evaluate_seed(seed)

        all_results.extend(results)

        for row in monitoring:
            row["Seed"] = seed

        all_monitoring.extend(monitoring)

    results_df = pd.DataFrame(all_results)

    summary_df = (
        results_df
        .groupby("Detector")
        .agg(
            Average_Alerts=("Total_Alerts", "mean"),
            Average_False_Alarms=("False_Alarms", "mean"),
            Detection_Rate=(
                "Drift_Detected",
                lambda x: (x == "Yes").mean() * 100
            ),
            Average_Delay=("Detection_Delay", "mean"),
            Average_Accuracy=("Accuracy", "mean"),
            Average_F1=("F1_Score", "mean"),
            Average_Runtime=("Runtime_Seconds", "mean")
        )
        .reset_index()
    )

    output_folder = os.path.join(
        PROJECT_ROOT,
        "experiments"
    )

    os.makedirs(output_folder, exist_ok=True)

    results_df.to_csv(
        os.path.join(
            output_folder,
            "incremental_detection_results.csv"
        ),
        index=False
    )

    summary_df.to_csv(
        os.path.join(
            output_folder,
            "incremental_detection_summary.csv"
        ),
        index=False
    )

    pd.DataFrame(all_monitoring).to_csv(
        os.path.join(
            output_folder,
            "incremental_detection_monitoring.csv"
        ),
        index=False
    )

    print("\n" + "=" * 65)
    print("INCREMENTAL DETECTOR PERFORMANCE SUMMARY")
    print("=" * 65)

    print(summary_df.to_string(index=False))

    print("\nFiles saved:")
    print("experiments/incremental_detection_results.csv")
    print("experiments/incremental_detection_summary.csv")
    print("experiments/incremental_detection_monitoring.csv")

    print("\nINCREMENTAL DETECTION EXPERIMENT COMPLETED!")


if __name__ == "__main__":
    main()
