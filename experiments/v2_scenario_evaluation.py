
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

WINDOW_SIZE = 200
WARNING_MULTIPLIER = 1.5
CONFIRMATION_MULTIPLIER = 2.5
PERSISTENCE_REQUIRED = 3
COOLDOWN_PERIOD = 200

SCENARIOS = {
    "sudden": [5000],
    "gradual": [4000],
    "incremental": [3000],
    "recurring": [2500, 5000, 7500]
}


class IncrementalDetectorV2:

    def __init__(self):

        self.baseline_errors = []
        self.recent_errors = deque(maxlen=WINDOW_SIZE)

        self.baseline_rate = None
        self.standard_error = None

        self.warning_threshold = None
        self.confirmation_threshold = None

        self.warning_count = 0
        self.cooldown = 0
        self.calibrated = False

    def empty_result(self):

        return {
            "warning": False,
            "drift_detected": False,
            "recent_error_rate": None,
            "baseline_error_rate": self.baseline_rate
        }

    def update(self, error, record):

        if INITIAL_SIZE <= record < BASELINE_END:

            self.baseline_errors.append(error)

            if record == BASELINE_END - 1:

                self.baseline_rate = float(
                    np.mean(self.baseline_errors)
                )

                self.standard_error = np.sqrt(
                    max(
                        self.baseline_rate *
                        (1 - self.baseline_rate),
                        0.0001
                    ) / WINDOW_SIZE
                )

                self.warning_threshold = (
                    self.baseline_rate
                    + WARNING_MULTIPLIER *
                    self.standard_error
                )

                self.confirmation_threshold = (
                    self.baseline_rate
                    + CONFIRMATION_MULTIPLIER *
                    self.standard_error
                )

                self.calibrated = True

            return self.empty_result()

        if not self.calibrated:
            return self.empty_result()

        self.recent_errors.append(error)

        if len(self.recent_errors) < WINDOW_SIZE:
            return self.empty_result()

        recent_rate = float(
            np.mean(self.recent_errors)
        )

        warning = (
            recent_rate > self.warning_threshold
        )

        confirmed = (
            recent_rate > self.confirmation_threshold
        )

        drift_detected = False

        if self.cooldown > 0:

            self.cooldown -= 1
            self.warning_count = 0

        else:

            if warning:
                self.warning_count += 1
            else:
                self.warning_count = 0

            if (
                confirmed
                and self.warning_count >= PERSISTENCE_REQUIRED
            ):

                drift_detected = True
                self.cooldown = COOLDOWN_PERIOD
                self.warning_count = 0

        return {
            "warning": warning,
            "drift_detected": drift_detected,
            "recent_error_rate": recent_rate,
            "baseline_error_rate": self.baseline_rate
        }


def evaluate_dataset(scenario, seed):

    print(
        f"\nScenario: {scenario.upper()} | Seed: {seed}"
    )

    filepath = os.path.join(
        PROJECT_ROOT,
        "data",
        "raw",
        "scenarios",
        f"seed_{seed}",
        f"{scenario}_drift_dataset.csv"
    )

    if not os.path.exists(filepath):
        raise FileNotFoundError(filepath)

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
    v2 = IncrementalDetectorV2()

    names = [
        "ADWIN",
        "Page_Hinkley",
        "DDM",
        "DriftGuard_Hybrid",
        "DriftGuard_Incremental_V2"
    ]

    events = {name: [] for name in names}
    previous = {name: False for name in names}

    actual = []
    predicted = []

    start_time = time.time()

    for record in range(INITIAL_SIZE, len(data)):

        current_X = X[record].reshape(1, -1)
        current_y = int(y[record])

        # Predict first, then update the model.
        prediction = int(
            model.predict(current_X)[0]
        )

        error = int(prediction != current_y)

        actual.append(current_y)
        predicted.append(prediction)

        signals = detectors.update(error)

        hybrid_result = hybrid.update(signals)

        v2_result = v2.update(error, record)

        current_signals = {
            "ADWIN": bool(signals["ADWIN"]),
            "Page_Hinkley": bool(signals["Page_Hinkley"]),
            "DDM": bool(signals["DDM"]),
            "DriftGuard_Hybrid": bool(
                hybrid_result["drift_detected"]
            ),
            "DriftGuard_Incremental_V2": bool(
                v2_result["drift_detected"]
            )
        }

        for name in names:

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

    drift_points = SCENARIOS[scenario]

    for name in names:

        alert_events = events[name]

        matched_events = set()
        delays = []

        # Match each transition with one alert.
        for i, onset in enumerate(drift_points):

            end = (
                drift_points[i + 1]
                if i + 1 < len(drift_points)
                else len(data)
            )

            candidates = [
                event for event in alert_events
                if onset <= event < end
                and event not in matched_events
            ]

            if candidates:

                detection = min(candidates)

                matched_events.add(detection)

                delays.append(detection - onset)

        false_alarms = sum(
            event < drift_points[0]
            for event in alert_events
        )

        detected = len(delays)

        detection_rate = (
            detected / len(drift_points)
        ) * 100

        average_delay = (
            float(np.mean(delays))
            if delays else None
        )

        results.append({
            "Scenario": scenario,
            "Seed": seed,
            "Detector": name,
            "Total_Alerts": len(alert_events),
            "False_Alarms": false_alarms,
            "Expected_Transitions": len(drift_points),
            "Detected_Transitions": detected,
            "Detection_Rate": round(
                detection_rate, 2
            ),
            "Average_Delay": (
                round(average_delay, 2)
                if average_delay is not None else None
            ),
            "Accuracy": round(accuracy, 4),
            "F1_Score": round(f1, 4),
            "Runtime_Seconds": round(runtime, 4)
        })

    print(
        f"Accuracy: {accuracy:.4f} | "
        f"F1: {f1:.4f} | Runtime: {runtime:.2f}s"
    )

    return results


def main():

    print("=" * 70)
    print("DRIFTGUARD V2 MULTI-SCENARIO EVALUATION")
    print("=" * 70)

    all_results = []

    for scenario in SCENARIOS:

        for seed in SEEDS:

            results = evaluate_dataset(
                scenario,
                seed
            )

            all_results.extend(results)

    results_df = pd.DataFrame(all_results)

    summary_df = (
        results_df
        .groupby(["Scenario", "Detector"])
        .agg(
            Average_Alerts=("Total_Alerts", "mean"),
            Average_False_Alarms=("False_Alarms", "mean"),
            Average_Detection_Rate=("Detection_Rate", "mean"),
            Average_Delay=("Average_Delay", "mean"),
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

    results_df.to_csv(
        os.path.join(
            output_folder,
            "v2_scenario_results.csv"
        ),
        index=False
    )

    summary_df.to_csv(
        os.path.join(
            output_folder,
            "v2_scenario_summary.csv"
        ),
        index=False
    )

    print("\n" + "=" * 70)
    print("V2 MULTI-SCENARIO PERFORMANCE SUMMARY")
    print("=" * 70)

    print(summary_df.to_string(index=False))

    print("\nFiles saved:")
    print("experiments/v2_scenario_results.csv")
    print("experiments/v2_scenario_summary.csv")

    print("\nV2 MULTI-SCENARIO EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
