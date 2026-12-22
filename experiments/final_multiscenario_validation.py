
import os
import sys
import time
from collections import deque

import numpy as np
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from src.drift_detectors import DriftDetectors
from src.hybrid_detector import HybridDriftDetector


SEEDS = [21, 42, 63, 84, 105]

SCENARIOS = {
    "sudden": {
        "filename": "sudden_drift_dataset.csv",
        "onsets": [5000]
    },

    "gradual": {
        "filename": "gradual_drift_dataset.csv",
        "onsets": [4000]
    },

    "incremental": {
        "filename": "incremental_drift_dataset.csv",
        "onsets": [3000]
    },

    "recurring": {
        "filename": "recurring_drift_dataset.csv",
        "onsets": [2500, 5000, 7500]
    }
}


INITIAL_SIZE = 1000
BASELINE_END = 2500

WINDOW_SIZE = 200

WARNING_MULTIPLIER = 1.5
CONFIRMATION_MULTIPLIER = 2.5

PERSISTENCE_REQUIRED = 3
COOLDOWN_PERIOD = 200


# ============================================================
# 2. INCREMENTAL DETECTOR V2
# ============================================================

class IncrementalDetectorV2:

    def __init__(self):

        self.baseline_errors = []

        self.recent_errors = deque(
            maxlen=WINDOW_SIZE
        )

        self.baseline_rate = None
        self.standard_error = None

        self.warning_threshold = None
        self.confirmation_threshold = None

        self.warning_count = 0
        self.cooldown = 0

        self.calibrated = False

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

            return False

        if not self.calibrated:
            return False

        self.recent_errors.append(error)

        if len(self.recent_errors) < WINDOW_SIZE:
            return False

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

        return drift_detected


# ============================================================
# 3. CORRECTED EVENT MATCHING
# ============================================================

def match_events(alerts, onsets, total_records):

    alerts = sorted(alerts)

    # Alerts before the first drift onset.
    false_alarms = [
        alert for alert in alerts
        if alert < onsets[0]
    ]

    matched_alerts = set()

    detection_delays = []

    # Match alerts to individual drift intervals.
    for index, onset in enumerate(onsets):

        if index < len(onsets) - 1:

            interval_end = onsets[index + 1]

        else:

            interval_end = total_records

        candidates = [
            alert for alert in alerts
            if onset <= alert < interval_end
        ]

        if candidates:

            detection = min(candidates)

            matched_alerts.add(detection)

            detection_delays.append(
                detection - onset
            )

    detected_transitions = len(
        detection_delays
    )

    # Alerts after drift onset that are not the first
    # matched alert for their transition.
    extra_alerts = [
        alert for alert in alerts
        if alert >= onsets[0]
        and alert not in matched_alerts
    ]

    return {

        "Detected_Transitions":
            detected_transitions,

        "Total_Transitions":
            len(onsets),

        "False_Alarms":
            len(false_alarms),

        "Extra_Post_Drift_Alerts":
            len(extra_alerts),

        "Detection_Delays":
            detection_delays
    }


# ============================================================
# 4. EVALUATE ONE DATASET
# ============================================================

def evaluate_dataset(seed, scenario, config):

    print("\n" + "=" * 65)

    print(
        "SCENARIO:",
        scenario.upper(),
        "| SEED:",
        seed
    )

    print("=" * 65)

    filepath = os.path.join(
        PROJECT_ROOT,
        "data",
        "raw",
        "scenarios",
        f"seed_{seed}",
        config["filename"]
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

    # --------------------------------------------------------
    # INITIAL MODEL TRAINING
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # INITIALIZE DETECTORS
    # --------------------------------------------------------

    detectors = DriftDetectors()

    hybrid = HybridDriftDetector()

    v2 = IncrementalDetectorV2()

    detector_names = [

        "ADWIN",

        "Page_Hinkley",

        "DDM",

        "DriftGuard_Hybrid",

        "DriftGuard_Incremental_V2"
    ]

    events = {
        name: [] for name in detector_names
    }

    previous = {
        name: False for name in detector_names
    }

    actual = []

    predicted = []

    start_time = time.time()

    # --------------------------------------------------------
    # ONLINE STREAM PROCESSING
    # --------------------------------------------------------

    for record in range(
        INITIAL_SIZE,
        len(data)
    ):

        current_X = X[record].reshape(1, -1)

        current_y = int(y[record])

        # Predict before learning current sample.
        prediction = int(
            model.predict(current_X)[0]
        )

        error = int(
            prediction != current_y
        )

        actual.append(current_y)

        predicted.append(prediction)

        # Update conventional detectors.
        signals = detectors.update(error)

        # Update hybrid detector.
        hybrid_result = hybrid.update(signals)

        # Update Incremental V2.
        v2_alert = v2.update(
            error,
            record
        )

        current_signals = {

            "ADWIN": bool(
                signals["ADWIN"]
            ),

            "Page_Hinkley": bool(
                signals["Page_Hinkley"]
            ),

            "DDM": bool(
                signals["DDM"]
            ),

            "DriftGuard_Hybrid": bool(
                hybrid_result["drift_detected"]
            ),

            "DriftGuard_Incremental_V2": bool(
                v2_alert
            )
        }

        # Record only rising-edge alerts.
        for name in detector_names:

            current = current_signals[name]

            if current and not previous[name]:

                events[name].append(record)

            previous[name] = current

        # Learn after prediction and detector updates.
        model.partial_fit(
            current_X,
            np.array([current_y])
        )

    runtime = time.time() - start_time

    # --------------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------------

    accuracy = accuracy_score(
        actual,
        predicted
    )

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    # --------------------------------------------------------
    # DETECTOR PERFORMANCE
    # --------------------------------------------------------

    results = []

    onsets = config["onsets"]

    for name in detector_names:

        alerts = events[name]

        matching = match_events(
            alerts,
            onsets,
            len(data)
        )

        delays = matching["Detection_Delays"]

        average_delay = (
            float(np.mean(delays))
            if delays else np.nan
        )

        detection_rate = (
            matching["Detected_Transitions"]
            / matching["Total_Transitions"]
            * 100
        )

        results.append({

            "Seed": seed,

            "Scenario": scenario,

            "Detector": name,

            "Total_Alerts": len(alerts),

            "Detected_Transitions":
                matching["Detected_Transitions"],

            "Total_Transitions":
                matching["Total_Transitions"],

            "Detection_Rate":
                detection_rate,

            "False_Alarms":
                matching["False_Alarms"],

            "Extra_Post_Drift_Alerts":
                matching["Extra_Post_Drift_Alerts"],

            "Average_Delay":
                average_delay,

            "Accuracy":
                round(accuracy, 5),

            "F1_Score":
                round(f1, 5),

            "Runtime_Seconds":
                round(runtime, 4)
        })

    print(
        f"Accuracy: {accuracy:.4f} | "
        f"F1: {f1:.4f} | "
        f"Runtime: {runtime:.2f}s"
    )

    return results


# ============================================================
# 5. MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 70)

    print(
        "DRIFTGUARD FINAL MULTI-SCENARIO VALIDATION"
    )

    print("=" * 70)

    all_results = []

    total = (
        len(SEEDS)
        * len(SCENARIOS)
    )

    completed = 0

    # --------------------------------------------------------
    # RUN ALL 20 DATASETS
    # --------------------------------------------------------

    for scenario, config in SCENARIOS.items():

        for seed in SEEDS:

            results = evaluate_dataset(
                seed,
                scenario,
                config
            )

            all_results.extend(results)

            completed += 1

            print(
                f"\nDataset progress: "
                f"{completed}/{total}"
            )

    # --------------------------------------------------------
    # CREATE RESULTS DATAFRAME
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    # --------------------------------------------------------
    # CREATE SUMMARY
    # --------------------------------------------------------

    summary_df = (

        results_df

        .groupby(
            ["Scenario", "Detector"]
        )

        .agg(

            Average_Alerts=(
                "Total_Alerts",
                "mean"
            ),

            Average_False_Alarms=(
                "False_Alarms",
                "mean"
            ),

            Average_Extra_Alerts=(
                "Extra_Post_Drift_Alerts",
                "mean"
            ),

            Average_Detection_Rate=(
                "Detection_Rate",
                "mean"
            ),

            Average_Delay=(
                "Average_Delay",
                "mean"
            ),

            Average_Accuracy=(
                "Accuracy",
                "mean"
            ),

            Average_F1=(
                "F1_Score",
                "mean"
            ),

            Average_Runtime=(
                "Runtime_Seconds",
                "mean"
            )
        )

        .reset_index()
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    output_folder = os.path.join(
        PROJECT_ROOT,
        "experiments"
    )

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    results_path = os.path.join(
        output_folder,
        "final_multiscenario_results.csv"
    )

    summary_path = os.path.join(
        output_folder,
        "final_multiscenario_summary.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # --------------------------------------------------------
    # DISPLAY FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        "FINAL MULTI-SCENARIO SUMMARY"
    )

    print("=" * 70)

    print(
        summary_df.to_string(
            index=False
        )
    )

    print("\nFiles saved successfully:")

    print(
        "experiments/final_multiscenario_results.csv"
    )

    print(
        "experiments/final_multiscenario_summary.csv"
    )

    print("\nFINAL VALIDATION COMPLETED!")


# ============================================================
# 6. EXECUTION
# ============================================================

if __name__ == "__main__":

    main()
