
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


# =========================================================
# EXPERIMENT CONFIGURATION
# =========================================================

SEEDS = [21, 42, 63, 84, 105]

SCENARIOS = {
    "sudden": [5000],
    "gradual": [4000],
    "incremental": [3000],
    "recurring": [2500, 5000, 7500]
}

INITIAL_SIZE = 1000

DETECTOR_NAMES = [
    "ADWIN",
    "Equal_Weight",
    "Adaptive_Weight",
    "Dynamic_Threshold",
    "Persistence",
    "Full_Hybrid"
]


# =========================================================
# ABLATION DETECTOR
# =========================================================

class AblationDetector:

    def __init__(self, variant):

        self.variant = variant

        self.names = [
            "ADWIN",
            "Page_Hinkley",
            "DDM"
        ]

        self.weights = {
            name: 1 / 3
            for name in self.names
        }

        self.learning_rate = 0.02

        self.calibration_size = 100
        self.calibration_scores = []

        self.threshold = None

        self.minimum_threshold = 0.25
        self.maximum_threshold = 0.85

        self.warning_threshold = 0.20

        self.recent_scores = []
        self.persistence_window = 5
        self.persistence_required = 2

        self.total_alerts = 0

    def calculate_score(self, signals):

        return sum(
            self.weights[name] * int(
                bool(signals.get(name, False))
            )
            for name in self.names
        )

    def calibrate(self):

        values = np.asarray(
            self.calibration_scores,
            dtype=float
        )

        median = np.median(values)

        mad = np.median(
            np.abs(values - median)
        )

        threshold = (
            median + 3.0 * 1.4826 * mad
        )

        self.threshold = float(
            np.clip(
                threshold,
                self.minimum_threshold,
                self.maximum_threshold
            )
        )

    def update_weights(self, signals):

        active = [
            name for name in self.names
            if bool(signals.get(name, False))
        ]

        if not active:
            return

        for name in self.names:

            if name in active:
                self.weights[name] *= (
                    1 + self.learning_rate
                )
            else:
                self.weights[name] *= (
                    1 - self.learning_rate
                )

        total = sum(self.weights.values())

        if total > 0:

            for name in self.names:
                self.weights[name] /= total

    def update(self, signals):

        score = self.calculate_score(signals)

        calibrated_now = False

        # Dynamic threshold calibration is used
        # only by variants D and F.

        if self.variant in ["D", "F"]:

            if self.threshold is None:

                self.calibration_scores.append(score)

                if len(self.calibration_scores) >= (
                    self.calibration_size
                ):

                    self.calibrate()
                    calibrated_now = True

        # Maintain recent score history.

        self.recent_scores.append(score)

        if len(self.recent_scores) > (
            self.persistence_window
        ):
            self.recent_scores.pop(0)

        # Fixed threshold for variants B, C and E.
        # Dynamic threshold for variants D and F.

        if self.variant in ["D", "F"]:
            threshold = self.threshold
        else:
            threshold = 0.50

        drift_detected = False

        if not calibrated_now:

            weighted_alert = (
                threshold is not None
                and score >= threshold
            )

            # A: ADWIN-only is handled separately.
            # B: Equal-weight voting.
            # C: Adaptive-weight voting.
            # D: Dynamic threshold without persistence.
            # E: Equal-weight voting with persistence.
            # F: Full hybrid.

            if self.variant in ["B", "C", "D"]:

                drift_detected = weighted_alert

            elif self.variant in ["E", "F"]:

                persistence_count = sum(
                    value >= self.warning_threshold
                    for value in self.recent_scores
                )

                persistent_alert = (
                    persistence_count
                    >= self.persistence_required
                )

                drift_detected = (
                    weighted_alert or persistent_alert
                )

        # Update weights only after scoring.
        # This keeps current decisions independent
        # of the current record's weight update.

        if self.variant in ["C", "F"]:
            self.update_weights(signals)

        if drift_detected:
            self.total_alerts += 1

        return drift_detected


# =========================================================
# EVALUATE ONE DATASET
# =========================================================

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

    data = pd.read_csv(filepath)

    X = data.drop(
        columns=["target", "true_drift"]
    ).values

    y = data["target"].values

    drift_points = SCENARIOS[scenario]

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

    # Independent ablation configurations.

    ablation = {
        "B": AblationDetector("B"),
        "C": AblationDetector("C"),
        "D": AblationDetector("D"),
        "E": AblationDetector("E"),
        "F": AblationDetector("F")
    }

    variant_names = {
        "A": "ADWIN",
        "B": "Equal_Weight",
        "C": "Adaptive_Weight",
        "D": "Dynamic_Threshold",
        "E": "Persistence",
        "F": "Full_Hybrid"
    }

    events = {
        name: []
        for name in DETECTOR_NAMES
    }

    previous = {
        name: False
        for name in DETECTOR_NAMES
    }

    actual = []
    predicted = []

    start_time = time.time()

    for record in range(
        INITIAL_SIZE,
        len(data)
    ):

        current_X = X[record].reshape(1, -1)
        current_y = int(y[record])

        # Prequential evaluation:
        # Predict before learning the current record.

        prediction = int(
            model.predict(current_X)[0]
        )

        error = int(
            prediction != current_y
        )

        actual.append(current_y)
        predicted.append(prediction)

        # Shared detector error stream.

        signals = detectors.update(error)

        current_results = {}

        # A: ADWIN baseline.

        current_results["ADWIN"] = bool(
            signals["ADWIN"]
        )

        # B-F: Hybrid ablation variants.

        for key, detector in ablation.items():

            current_results[
                variant_names[key]
            ] = detector.update(signals)

        # Record only rising-edge alert events.

        for name in DETECTOR_NAMES:

            current = current_results[name]

            if current and not previous[name]:
                events[name].append(record)

            previous[name] = current

        # Update model after prediction and detection.

        model.partial_fit(
            current_X,
            np.array([current_y])
        )

    runtime = time.time() - start_time

    accuracy = accuracy_score(
        actual,
        predicted
    )

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    results = []

    # Evaluate each detector.

    for name in DETECTOR_NAMES:

        detector_events = events[name]

        matched_events = set()
        delays = []

        for drift_point in drift_points:

            candidates = [
                event
                for event in detector_events
                if event >= drift_point
                and event not in matched_events
            ]

            if candidates:

                first_event = min(candidates)

                matched_events.add(first_event)

                delays.append(
                    first_event - drift_point
                )

        # False alarms are alerts before
        # the first configured drift onset.

        false_alarms = [
            event
            for event in detector_events
            if event < drift_points[0]
        ]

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

            "Total_Alerts": len(detector_events),

            "False_Alarms": len(false_alarms),

            "Transitions_Expected": len(drift_points),

            "Transitions_Detected": detected,

            "Detection_Rate": round(
                detection_rate, 2
            ),

            "Average_Delay": (
                round(average_delay, 2)
                if average_delay is not None
                else None
            ),

            "Accuracy": round(accuracy, 4),

            "F1_Score": round(f1, 4),

            "Shared_Runtime": round(runtime, 4)
        })

    print(
        f"Accuracy: {accuracy:.4f} | "
        f"F1: {f1:.4f} | "
        f"Runtime: {runtime:.2f}s"
    )

    return results


# =========================================================
# MAIN EXPERIMENT
# =========================================================

def main():

    print("=" * 75)
    print("DRIFTGUARD HYBRID DETECTOR ABLATION STUDY")
    print("=" * 75)

    all_results = []

    for scenario in SCENARIOS:

        for seed in SEEDS:

            results = evaluate_dataset(
                scenario,
                seed
            )

            all_results.extend(results)

    results_df = pd.DataFrame(all_results)

    os.makedirs(
        os.path.join(PROJECT_ROOT, "experiments"),
        exist_ok=True
    )

    results_path = os.path.join(
        PROJECT_ROOT,
        "experiments",
        "hybrid_ablation_results.csv"
    )

    summary_path = os.path.join(
        PROJECT_ROOT,
        "experiments",
        "hybrid_ablation_summary.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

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
            Average_Runtime=("Shared_Runtime", "mean")
        )
        .reset_index()
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 75)
    print("DRIFTGUARD ABLATION STUDY SUMMARY")
    print("=" * 75)

    print(
        summary_df.to_string(index=False)
    )

    print("\nFiles saved:")
    print(results_path)
    print(summary_path)

    print("\nABLATION STUDY COMPLETED!")


if __name__ == "__main__":
    main()
