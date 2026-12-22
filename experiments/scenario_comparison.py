
import os
import sys
import time
import numpy as np
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from src.drift_detectors import DriftDetectors
from src.hybrid_detector import HybridDriftDetector


DATA_FOLDER = os.path.join(
    PROJECT_ROOT, "data", "raw", "scenarios"
)

OUTPUT_FOLDER = os.path.join(
    PROJECT_ROOT, "experiments"
)

INITIAL_SIZE = 1000


# ==========================================
# SCENARIO CONFIGURATION
# ==========================================

SCENARIOS = {
    "sudden_drift": {
        "file": "sudden_drift_dataset.csv",
        "transitions": [5000],
        "description": "Abrupt concept change"
    },

    "gradual_drift": {
        "file": "gradual_drift_dataset.csv",
        "transitions": [4000, 6000],
        "description": "Probabilistic transition from old to new concept"
    },

    "incremental_drift": {
        "file": "incremental_drift_dataset.csv",
        "transitions": [3000, 7000],
        "description": "Progressive change in feature-label relationship"
    },

    "recurring_drift": {
        "file": "recurring_drift_dataset.csv",
        "transitions": [2500, 5000, 7500],
        "description": "Previously observed concepts return"
    }
}


# ==========================================
# MODEL CREATION
# ==========================================

def create_model():

    return SGDClassifier(
        loss="log_loss",
        random_state=42,
        learning_rate="optimal"
    )


def train_initial_model(X, y):

    model = create_model()

    model.partial_fit(
        X[:INITIAL_SIZE],
        y[:INITIAL_SIZE],
        classes=np.array([0, 1])
    )

    return model


# ==========================================
# RUN ONE SCENARIO
# ==========================================

def run_scenario(scenario_name, config):

    print("\n" + "=" * 65)
    print("TESTING SCENARIO:", scenario_name.upper())
    print("=" * 65)

    filepath = os.path.join(
        DATA_FOLDER,
        config["file"]
    )

    if not os.path.exists(filepath):

        print("Dataset not found:", filepath)
        return [], []

    data = pd.read_csv(filepath)

    X = data.drop(
        columns=["target", "true_drift"]
    ).values

    y = data["target"].values.astype(int)

    model = train_initial_model(X, y)

    detectors = DriftDetectors()
    hybrid = HybridDriftDetector()

    detector_names = [
        "ADWIN",
        "Page_Hinkley",
        "DDM",
        "DriftGuard_Hybrid"
    ]

    alert_counts = {
        name: 0 for name in detector_names
    }

    previous_alerts = {
        name: False for name in detector_names
    }

    first_detection = {
        name: None for name in detector_names
    }

    predictions = []
    actual_values = []

    monitoring_rows = []
    event_rows = []

    start_time = time.time()

    for index in range(INITIAL_SIZE, len(X)):

        current_X = X[index:index + 1]
        current_y = y[index:index + 1]

        # Predict before updating the model.
        prediction = int(model.predict(current_X)[0])

        actual = int(current_y[0])

        error = int(prediction != actual)

        predictions.append(prediction)
        actual_values.append(actual)

        # Update the three base detectors.
        signals = detectors.update(error)

        # Update the hybrid detector.
        hybrid_result = hybrid.update(signals)

        all_signals = {
            "ADWIN": bool(signals["ADWIN"]),
            "Page_Hinkley": bool(signals["Page_Hinkley"]),
            "DDM": bool(signals["DDM"]),
            "DriftGuard_Hybrid": bool(
                hybrid_result["drift_detected"]
            )
        }

        current_row = {
            "scenario": scenario_name,
            "record": index,
            "prediction": prediction,
            "actual": actual,
            "error": error,
            "hybrid_score": hybrid_result["hybrid_score"],
            "hybrid_threshold": hybrid_result["threshold"]
        }

        # Count rising-edge alerts only.
        for detector_name, alert in all_signals.items():

            current_row[detector_name] = alert

            if alert and not previous_alerts[detector_name]:

                alert_counts[detector_name] += 1

                if first_detection[detector_name] is None:

                    first_detection[detector_name] = index

                event_rows.append({
                    "scenario": scenario_name,
                    "detector": detector_name,
                    "detection_record": index,
                    "alert_number": alert_counts[detector_name]
                })

            previous_alerts[detector_name] = alert

        monitoring_rows.append(current_row)

        # Update model after prediction and detection.
        model.partial_fit(current_X, current_y)

    execution_time = time.time() - start_time

    accuracy = accuracy_score(
        actual_values,
        predictions
    )

    f1 = f1_score(
        actual_values,
        predictions,
        zero_division=0
    )

    print("Dataset shape:", data.shape)
    print("Accuracy:", round(accuracy, 4))
    print("F1 Score:", round(f1, 4))
    print("Execution time:", round(execution_time, 4))

    print("\nDetection summary:")

    result_rows = []

    first_transition = config["transitions"][0]

    for detector_name in detector_names:

        first_record = first_detection[detector_name]

        if first_record is None:

            delay = None
            detected = "No"

        else:

            delay = first_record - first_transition
            detected = "Yes"

        false_alarms = sum(
            1
            for event in event_rows
            if event["detector"] == detector_name
            and event["detection_record"] < first_transition
        )

        result = {
            "Scenario": scenario_name,
            "Detector": detector_name,
            "Total_Alert_Events": alert_counts[detector_name],
            "False_Alarms_Before_First_Transition": false_alarms,
            "Drift_Detected": detected,
            "First_Detection_Record": first_record,
            "Detection_Delay_From_First_Transition": delay,
            "Accuracy": round(accuracy, 4),
            "F1_Score": round(f1, 4),
            "Execution_Time_Seconds": round(execution_time, 4)
        }

        result_rows.append(result)

        print(
            detector_name,
            "| Alerts:", alert_counts[detector_name],
            "| First detection:", first_record,
            "| Delay:", delay
        )

    print("\nScenario completed:", scenario_name)

    return result_rows, monitoring_rows, event_rows


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def main():

    print("=" * 65)
    print("DRIFTGUARD MULTIPLE SCENARIO DETECTOR COMPARISON")
    print("=" * 65)

    all_results = []
    all_monitoring = []
    all_events = []

    for scenario_name, config in SCENARIOS.items():

        results, monitoring, events = run_scenario(
            scenario_name,
            config
        )

        all_results.extend(results)
        all_monitoring.extend(monitoring)
        all_events.extend(events)

    # Save results.
    results_df = pd.DataFrame(all_results)

    monitoring_df = pd.DataFrame(all_monitoring)

    events_df = pd.DataFrame(all_events)

    results_path = os.path.join(
        OUTPUT_FOLDER,
        "scenario_comparison_results.csv"
    )

    monitoring_path = os.path.join(
        OUTPUT_FOLDER,
        "scenario_comparison_monitoring.csv"
    )

    events_path = os.path.join(
        OUTPUT_FOLDER,
        "scenario_detection_events.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    monitoring_df.to_csv(
        monitoring_path,
        index=False
    )

    events_df.to_csv(
        events_path,
        index=False
    )

    # Final comparison.
    print("\n" + "=" * 65)
    print("FINAL MULTIPLE SCENARIO COMPARISON")
    print("=" * 65)

    if not results_df.empty:

        print(
            results_df.to_string(index=False)
        )

    print("\nFiles saved successfully:")

    print(results_path)
    print(monitoring_path)
    print(events_path)

    print("\n" + "=" * 65)
    print("STAGE 18 STEP 2 COMPLETED!")
    print("=" * 65)


if __name__ == "__main__":

    main()
