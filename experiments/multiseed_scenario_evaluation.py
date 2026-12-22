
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


SCENARIOS = {
    "sudden": {
        "file": "sudden_drift_dataset.csv",
        "drift_point": 5000
    },
    "gradual": {
        "file": "gradual_drift_dataset.csv",
        "drift_point": 4000
    },
    "incremental": {
        "file": "incremental_drift_dataset.csv",
        "drift_point": 3000
    },
    "recurring": {
        "file": "recurring_drift_dataset.csv",
        "drift_point": 2500
    }
}

SEEDS = [21, 42, 63, 84, 105]

INITIAL_SIZE = 1000

DETECTOR_NAMES = [
    "ADWIN",
    "Page_Hinkley",
    "DDM",
    "DriftGuard_Hybrid"
]


def run_experiment(scenario_name, seed):

    scenario = SCENARIOS[scenario_name]

    file_path = os.path.join(
        "data",
        "raw",
        "scenarios",
        scenario["file"]
    )

    data = pd.read_csv(file_path)

    X = data.drop(
        columns=["target", "true_drift"]
    ).values

    y = data["target"].values

    drift_point = scenario["drift_point"]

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

    events = {
        name: [] for name in DETECTOR_NAMES
    }

    previous = {
        name: False for name in DETECTOR_NAMES
    }

    actual = []
    predicted = []

    start = time.time()

    for record in range(INITIAL_SIZE, len(data)):

        current_X = X[record].reshape(1, -1)
        current_y = int(y[record])

        prediction = int(
            model.predict(current_X)[0]
        )

        error = int(prediction != current_y)

        actual.append(current_y)
        predicted.append(prediction)

        signals = detectors.update(error)

        hybrid_result = hybrid.update(signals)

        current_signals = {
            "ADWIN": bool(signals["ADWIN"]),
            "Page_Hinkley": bool(
                signals["Page_Hinkley"]
            ),
            "DDM": bool(signals["DDM"]),
            "DriftGuard_Hybrid": bool(
                hybrid_result["drift_detected"]
            )
        }

        for name in DETECTOR_NAMES:

            current = current_signals[name]

            if current and not previous[name]:
                events[name].append(record)

            previous[name] = current

        model.partial_fit(
            current_X,
            np.array([current_y])
        )

    runtime = time.time() - start

    accuracy = accuracy_score(actual, predicted)

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    results = []

    for name in DETECTOR_NAMES:

        detector_events = events[name]

        false_alarms = [
            event for event in detector_events
            if event < drift_point
        ]

        detected_events = [
            event for event in detector_events
            if event >= drift_point
        ]

        if detected_events:
            first_detection = detected_events[0]
            delay = first_detection - drift_point
            detected = "Yes"
        else:
            first_detection = None
            delay = None
            detected = "No"

        results.append({
            "Scenario": scenario_name,
            "Seed": seed,
            "Detector": name,
            "Total_Alerts": len(detector_events),
            "False_Alarms": len(false_alarms),
            "Drift_Detected": detected,
            "First_Detection": first_detection,
            "Detection_Delay": delay,
            "Accuracy": round(accuracy, 4),
            "F1_Score": round(f1, 4),
            "Runtime": round(runtime, 4)
        })

    print(
        f"{scenario_name} | Seed {seed} | "
        f"Accuracy: {accuracy:.4f} | F1: {f1:.4f}"
    )

    return results


if __name__ == "__main__":

    print("=" * 65)
    print("DRIFTGUARD MULTI-SEED SCENARIO EVALUATION")
    print("=" * 65)

    all_results = []

    for scenario_name in SCENARIOS:

        print("\nSCENARIO:", scenario_name.upper())

        for seed in SEEDS:

            results = run_experiment(
                scenario_name,
                seed
            )

            all_results.extend(results)

    results_df = pd.DataFrame(all_results)

    os.makedirs(
        "experiments",
        exist_ok=True
    )

    results_file = (
        "experiments/multiseed_scenario_results.csv"
    )

    summary_file = (
        "experiments/multiseed_scenario_summary.csv"
    )

    results_df.to_csv(
        results_file,
        index=False
    )

    summary_df = (
        results_df
        .groupby(["Scenario", "Detector"])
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
            Average_Runtime=("Runtime", "mean")
        )
        .reset_index()
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL SCENARIO COMPARISON")
    print("=" * 65)

    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print(results_file)
    print(summary_file)

    print("\nSTAGE 19 STEP 4 COMPLETED!")
