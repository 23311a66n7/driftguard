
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


SEEDS = [21, 42, 63, 84, 105]

SCENARIOS = {
    "sudden": {
        "drift_points": [5000]
    },
    "gradual": {
        "drift_points": [4000]
    },
    "incremental": {
        "drift_points": [3000]
    },
    "recurring": {
        "drift_points": [2500, 5000, 7500]
    }
}

DETECTOR_NAMES = [
    "ADWIN",
    "Page_Hinkley",
    "DDM",
    "DriftGuard_Hybrid"
]

INITIAL_SIZE = 1000


def evaluate_dataset(scenario_name, seed):

    print(
        f"\nScenario: {scenario_name.upper()} | Seed: {seed}"
    )

    folder = os.path.join(
        "data",
        "raw",
        "scenarios",
        f"seed_{seed}"
    )

    filepath = os.path.join(
        folder,
        f"{scenario_name}_drift_dataset.csv"
    )

    data = pd.read_csv(filepath)

    X = data.drop(
        columns=["target", "true_drift"]
    ).values

    y = data["target"].values

    drift_points = SCENARIOS[scenario_name]["drift_points"]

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

    start_time = time.time()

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
            "Page_Hinkley": bool(signals["Page_Hinkley"]),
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

    runtime = time.time() - start_time

    accuracy = accuracy_score(actual, predicted)

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    results = []

    for name in DETECTOR_NAMES:

        detector_events = events[name]

        # Match each known transition to the first
        # unused detection at or after that transition.
        matched_events = set()
        transition_delays = []

        for drift_point in drift_points:

            candidates = [
                event for event in detector_events
                if event >= drift_point
                and event not in matched_events
            ]

            if candidates:
                first_event = min(candidates)
                matched_events.add(first_event)
                transition_delays.append(
                    first_event - drift_point
                )

        # Count alerts before the first known transition.
        false_alarms = [
            event for event in detector_events
            if event < drift_points[0]
        ]

        detected_transitions = len(transition_delays)

        detection_rate = (
            detected_transitions / len(drift_points)
        ) * 100

        average_delay = (
            float(np.mean(transition_delays))
            if transition_delays else None
        )

        results.append({
            "Scenario": scenario_name,
            "Seed": seed,
            "Detector": name,
            "Total_Alert_Events": len(detector_events),
            "False_Alarms": len(false_alarms),
            "Transitions_Expected": len(drift_points),
            "Transitions_Detected": detected_transitions,
            "Detection_Rate_Percent": round(
                detection_rate, 2
            ),
            "Average_Detection_Delay": (
                round(average_delay, 2)
                if average_delay is not None else None
            ),
            "Accuracy": round(accuracy, 4),
            "F1_Score": round(f1, 4),
            "Runtime_Seconds": round(runtime, 4)
        })

    print(
        f"Accuracy: {accuracy:.4f} | "
        f"F1: {f1:.4f} | "
        f"Runtime: {runtime:.2f}s"
    )

    return results


def main():

    print("=" * 70)
    print("DRIFTGUARD CORRECTED MULTI-SEED EVALUATION")
    print("=" * 70)

    all_results = []

    for scenario_name in SCENARIOS:

        for seed in SEEDS:

            result = evaluate_dataset(
                scenario_name,
                seed
            )

            all_results.extend(result)

    results_df = pd.DataFrame(all_results)

    results_path = (
        "experiments/corrected_multiseed_results.csv"
    )

    summary_path = (
        "experiments/corrected_multiseed_summary.csv"
    )

    os.makedirs("experiments", exist_ok=True)

    results_df.to_csv(
        results_path,
        index=False
    )

    summary_df = (
        results_df
        .groupby(["Scenario", "Detector"])
        .agg(
            Average_Alerts=("Total_Alert_Events", "mean"),
            Average_False_Alarms=("False_Alarms", "mean"),
            Average_Detection_Rate=(
                "Detection_Rate_Percent", "mean"
            ),
            Average_Detection_Delay=(
                "Average_Detection_Delay", "mean"
            ),
            Average_Accuracy=("Accuracy", "mean"),
            Average_F1=("F1_Score", "mean"),
            Average_Runtime=("Runtime_Seconds", "mean")
        )
        .reset_index()
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("FINAL AVERAGE PERFORMANCE")
    print("=" * 70)

    print(summary_df.to_string(index=False))

    print("\nFiles saved:")
    print(results_path)
    print(summary_path)

    print("\nCORRECTED MULTI-SEED EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
