
import os
import sys
import time
import numpy as np
import pandas as pd

from collections import deque
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from src.drift_detectors import DriftDetectors
from src.hybrid_detector import HybridDriftDetector
from src.severity_engine import SeverityEngine


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "processed_dataset.csv"
)

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    "experiments",
    "adaptation_comparison_results.csv"
)

MONITORING_PATH = os.path.join(
    PROJECT_ROOT,
    "experiments",
    "adaptation_comparison_monitoring.csv"
)

INITIAL_SIZE = 1000
PERIODIC_INTERVAL = 1000
INCREMENTAL_WINDOW = 100
RETRAIN_WINDOW = 500


# --------------------------------------------------
# MODEL CREATION
# --------------------------------------------------

def create_model():

    return SGDClassifier(
        loss="log_loss",
        random_state=42,
        learning_rate="optimal"
    )


def train_fresh_model(X, y):

    model = create_model()

    model.partial_fit(
        X,
        y,
        classes=np.array([0, 1])
    )

    return model


# --------------------------------------------------
# RUN ONE ADAPTATION STRATEGY
# --------------------------------------------------

def run_strategy(strategy_name, X, y):

    print("\nRunning strategy:", strategy_name)

    model = train_fresh_model(
        X[:INITIAL_SIZE],
        y[:INITIAL_SIZE]
    )

    detectors = None
    hybrid = None
    severity_engine = None

    if strategy_name in [
        "ADWIN Adaptation",
        "DriftGuard Intelligent Adaptation"
    ]:

        detectors = DriftDetectors()

    if strategy_name == "DriftGuard Intelligent Adaptation":

        hybrid = HybridDriftDetector()
        severity_engine = SeverityEngine()

    predictions = []
    actual_values = []

    adaptation_count = 0
    action_counts = {}

    monitoring_rows = []

    recent_errors = deque(maxlen=100)

    previous_alert = False

    start_time = time.time()

    for index in range(INITIAL_SIZE, len(X)):

        current_X = X[index:index + 1]
        current_y = y[index:index + 1]

        # 1. Predict before updating the model.
        prediction = model.predict(current_X)[0]

        actual = int(current_y[0])
        error = int(prediction != actual)

        predictions.append(int(prediction))
        actual_values.append(actual)

        recent_errors.append(error)

        error_rate = (
            sum(recent_errors) / len(recent_errors)
        )

        action = "ONLINE_UPDATE"
        severity_level = "Not applicable"
        alert = False

        # Store the currently observed record.
        history_start = max(
            INITIAL_SIZE,
            index - RETRAIN_WINDOW + 1
        )

        recent_X = X[history_start:index + 1]
        recent_y = y[history_start:index + 1]

        # --------------------------------------------------
        # STRATEGY 1: STANDARD ONLINE LEARNING
        # --------------------------------------------------

        if strategy_name == "Standard Online Learning":

            model.partial_fit(current_X, current_y)

        # --------------------------------------------------
        # STRATEGY 2: PERIODIC RETRAINING
        # --------------------------------------------------

        elif strategy_name == "Periodic Retraining":

            evaluated_records = index - INITIAL_SIZE + 1

            if evaluated_records % PERIODIC_INTERVAL == 0:

                model = train_fresh_model(
                    recent_X,
                    recent_y
                )

                action = "PERIODIC_RETRAIN"
                adaptation_count += 1

            else:

                model.partial_fit(current_X, current_y)

        # --------------------------------------------------
        # STRATEGY 3: ADWIN-BASED ADAPTATION
        # --------------------------------------------------

        elif strategy_name == "ADWIN Adaptation":

            signals = detectors.update(error)

            alert = bool(signals["ADWIN"])

            if alert and not previous_alert:

                model.partial_fit(
                    X[max(INITIAL_SIZE, index - INCREMENTAL_WINDOW + 1):index + 1],
                    y[max(INITIAL_SIZE, index - INCREMENTAL_WINDOW + 1):index + 1]
                )

                action = "ADWIN_INCREMENTAL_UPDATE"
                adaptation_count += 1

            else:

                model.partial_fit(current_X, current_y)

            previous_alert = alert

        # --------------------------------------------------
        # STRATEGY 4: DRIFTGUARD INTELLIGENT ADAPTATION
        # --------------------------------------------------

        elif strategy_name == "DriftGuard Intelligent Adaptation":

            signals = detectors.update(error)

            hybrid_result = hybrid.update(signals)

            alert = bool(
                hybrid_result["drift_detected"]
            )

            if alert and not previous_alert:

                severity_result = severity_engine.estimate_severity(
                    hybrid_result["hybrid_score"],
                    hybrid_result["threshold"],
                    error_rate
                )

                severity_level = severity_result["severity_level"]

                if severity_level == "Low":

                    model.partial_fit(
                        current_X,
                        current_y
                    )

                    action = "RETAIN_AND_UPDATE"

                elif severity_level == "Medium":

                    incremental_start = max(
                        INITIAL_SIZE,
                        index - INCREMENTAL_WINDOW + 1
                    )

                    model.partial_fit(
                        X[incremental_start:index + 1],
                        y[incremental_start:index + 1]
                    )

                    action = "INCREMENTAL_UPDATE"

                elif severity_level == "High":

                    model = train_fresh_model(
                        recent_X,
                        recent_y
                    )

                    action = "FULL_RETRAINING"

                else:

                    model.partial_fit(
                        current_X,
                        current_y
                    )

                    action = "ONLINE_UPDATE"

                adaptation_count += 1

            else:

                model.partial_fit(current_X, current_y)

            previous_alert = alert

        # Count the type of action.
        if action not in action_counts:

            action_counts[action] = 0

        if action != "ONLINE_UPDATE":

            action_counts[action] += 1

        monitoring_rows.append({
            "strategy": strategy_name,
            "record": index,
            "prediction": int(prediction),
            "actual": actual,
            "error": error,
            "error_rate": round(error_rate, 4),
            "drift_alert": alert,
            "severity": severity_level,
            "action": action
        })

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

    result = {
        "Strategy": strategy_name,
        "Accuracy": round(accuracy, 4),
        "F1_Score": round(f1, 4),
        "Adaptation_Actions": adaptation_count,
        "Execution_Time_Seconds": round(execution_time, 4)
    }

    print("Accuracy:", result["Accuracy"])
    print("F1 Score:", result["F1_Score"])
    print("Adaptation Actions:", adaptation_count)
    print("Execution Time:", result["Execution_Time_Seconds"])

    return result, monitoring_rows


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    print("=" * 60)
    print("DRIFTGUARD INTELLIGENT ADAPTATION COMPARISON")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):

        print("ERROR: Processed dataset not found.")
        print("Expected location:", DATA_PATH)
        return

    data = pd.read_csv(DATA_PATH)

    X = data.drop(
        columns=["target", "true_drift"]
    ).values

    y = data["target"].values.astype(int)

    print("\nDataset shape:", data.shape)
    print("Initial training records:", INITIAL_SIZE)
    print("Evaluation records:", len(data) - INITIAL_SIZE)

    strategies = [
        "Standard Online Learning",
        "Periodic Retraining",
        "ADWIN Adaptation",
        "DriftGuard Intelligent Adaptation"
    ]

    all_results = []
    all_monitoring = []

    for strategy in strategies:

        result, monitoring = run_strategy(
            strategy,
            X,
            y
        )

        all_results.append(result)
        all_monitoring.extend(monitoring)

    # Save comparison results.
    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Save record-level monitoring results.
    monitoring_df = pd.DataFrame(all_monitoring)

    monitoring_df.to_csv(
        MONITORING_PATH,
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL ADAPTATION COMPARISON")
    print("=" * 60)

    print(
        results_df.to_string(index=False)
    )

    print("\nResults saved:")
    print(OUTPUT_PATH)

    print("\nMonitoring data saved:")
    print(MONITORING_PATH)

    print("\nStage 16 experiment completed successfully!")


if __name__ == "__main__":

    main()
