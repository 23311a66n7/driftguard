
import os
import sys
import time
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


# Experiment configuration
N_SAMPLES = 10000
INITIAL_TRAINING_SIZE = 1000
DRIFT_POINT = 5000

RANDOM_SEEDS = [21, 42, 63, 84, 105]

DETECTORS = [
    "ADWIN",
    "Page_Hinkley",
    "DDM",
    "DriftGuard_Hybrid"
]


def generate_sudden_drift(seed):
    """Generate a sudden concept drift dataset."""

    rng = np.random.default_rng(seed)

    X = rng.normal(0, 1, (N_SAMPLES, 4))
    y = np.zeros(N_SAMPLES, dtype=int)

    old_signal = X[:, 0] + X[:, 1] - X[:, 2]
    new_signal = X[:, 2] + X[:, 3] - X[:, 0]

    y[:DRIFT_POINT] = (
        old_signal[:DRIFT_POINT] > 0
    ).astype(int)

    y[DRIFT_POINT:] = (
        new_signal[DRIFT_POINT:] > 0
    ).astype(int)

    return X, y


def run_experiment(seed):

    print("\n" + "=" * 60)
    print("RUNNING RANDOM SEED:", seed)
    print("=" * 60)

    start_time = time.time()

    X, y = generate_sudden_drift(seed)

    # Create a fresh model
    model = SGDClassifier(
        loss="log_loss",
        random_state=seed,
        learning_rate="optimal"
    )

    # Initial model training
    model.partial_fit(
        X[:INITIAL_TRAINING_SIZE],
        y[:INITIAL_TRAINING_SIZE],
        classes=np.array([0, 1])
    )

    # Fresh detector instances
    detectors = DriftDetectors()
    hybrid = HybridDriftDetector()

    previous_signals = {
        name: False for name in DETECTORS
    }

    detection_events = {
        name: [] for name in DETECTORS
    }

    y_actual = []
    y_predicted = []

    # Process the data stream
    for record in range(
        INITIAL_TRAINING_SIZE,
        N_SAMPLES
    ):

        current_X = X[record].reshape(1, -1)
        current_y = int(y[record])

        # Predict before learning the current label
        prediction = int(model.predict(current_X)[0])

        error = int(prediction != current_y)

        y_actual.append(current_y)
        y_predicted.append(prediction)

        # Update individual detectors
        signals = detectors.update(error)

        # Update hybrid detector
        hybrid_result = hybrid.update(signals)

        all_signals = {
            "ADWIN": bool(signals["ADWIN"]),
            "Page_Hinkley": bool(signals["Page_Hinkley"]),
            "DDM": bool(signals["DDM"]),
            "DriftGuard_Hybrid": bool(
                hybrid_result["drift_detected"]
            )
        }

        # Count rising-edge detection events
        for name in DETECTORS:

            current_signal = all_signals[name]

            if current_signal and not previous_signals[name]:
                detection_events[name].append(record)

            previous_signals[name] = current_signal

        # Update model after prediction and detection
        model.partial_fit(current_X, np.array([current_y]))

    accuracy = accuracy_score(y_actual, y_predicted)

    f1 = f1_score(
        y_actual,
        y_predicted,
        zero_division=0
    )

    runtime = time.time() - start_time

    results = []

    for name in DETECTORS:

        events = detection_events[name]

        false_alarms = [
            event for event in events
            if event < DRIFT_POINT
        ]

        post_drift_events = [
            event for event in events
            if event >= DRIFT_POINT
        ]

        if post_drift_events:
            first_detection = post_drift_events[0]
            delay = first_detection - DRIFT_POINT
            detected = "Yes"
        else:
            first_detection = None
            delay = None
            detected = "No"

        results.append({
            "Seed": seed,
            "Detector": name,
            "Total_Alert_Events": len(events),
            "False_Alarms": len(false_alarms),
            "Drift_Detected": detected,
            "First_Detection_Record": first_detection,
            "Detection_Delay": delay,
            "Accuracy": round(accuracy, 4),
            "F1_Score": round(f1, 4),
            "Runtime_Seconds": round(runtime, 4)
        })

    print("Accuracy:", round(accuracy, 4))
    print("F1-score:", round(f1, 4))

    return results


# Main experiment
if __name__ == "__main__":

    print("=" * 60)
    print("DRIFTGUARD MULTI-SEED PERFORMANCE EXPERIMENT")
    print("=" * 60)

    all_results = []

    for seed in RANDOM_SEEDS:
        seed_results = run_experiment(seed)
        all_results.extend(seed_results)

    results_df = pd.DataFrame(all_results)

    os.makedirs("experiments", exist_ok=True)

    results_path = (
        "experiments/multiseed_sudden_drift_results.csv"
    )

    summary_path = (
        "experiments/multiseed_sudden_drift_summary.csv"
    )

    # Save individual seed results
    results_df.to_csv(results_path, index=False)

    # Calculate average performance per detector
    summary_df = (
        results_df
        .groupby("Detector")
        .agg(
            Average_Alerts=("Total_Alert_Events", "mean"),
            Average_False_Alarms=("False_Alarms", "mean"),
            Detection_Rate=(
                "Drift_Detected",
                lambda values: (
                    values == "Yes"
                ).mean() * 100
            ),
            Average_Detection_Delay=("Detection_Delay", "mean"),
            Average_Accuracy=("Accuracy", "mean"),
            Average_F1=("F1_Score", "mean"),
            Average_Runtime=("Runtime_Seconds", "mean")
        )
        .reset_index()
    )

    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 60)
    print("MULTI-SEED EXPERIMENT RESULTS")
    print("=" * 60)

    print("\nIndividual results:")
    print(results_df.to_string(index=False))

    print("\nAverage results across five seeds:")
    print(summary_df.to_string(index=False))

    print("\nFiles saved successfully:")
    print(results_path)
    print(summary_path)

    print("\nSTAGE 19 STEP 3 COMPLETED!")
