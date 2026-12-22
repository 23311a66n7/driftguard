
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


# =========================================================
# CONFIGURATION
# =========================================================

SEEDS = [21, 42, 63, 84, 105]

INITIAL_SIZE = 1000
BASELINE_END = 2500
DRIFT_ONSET = 3000

BLOCK_SIZE = 100

CUSUM_K_MULTIPLIER = 0.5
CUSUM_H_MULTIPLIER = 4.0

MINIMUM_STD = 0.01

COOLDOWN_BLOCKS = 2

V2_WINDOW = 200
V2_WARNING_MULTIPLIER = 1.5
V2_CONFIRMATION_MULTIPLIER = 2.5
V2_PERSISTENCE = 3


# =========================================================
# EXISTING V2 DETECTOR
# =========================================================

class IncrementalDetectorV2:

    def __init__(self):

        self.baseline_errors = []
        self.recent_errors = deque(maxlen=V2_WINDOW)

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
                    ) / V2_WINDOW
                )

                self.warning_threshold = (
                    self.baseline_rate
                    + V2_WARNING_MULTIPLIER *
                    self.standard_error
                )

                self.confirmation_threshold = (
                    self.baseline_rate
                    + V2_CONFIRMATION_MULTIPLIER *
                    self.standard_error
                )

                self.calibrated = True

            return False

        if not self.calibrated:
            return False

        self.recent_errors.append(error)

        if len(self.recent_errors) < V2_WINDOW:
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

        detected = False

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
                and self.warning_count >= V2_PERSISTENCE
            ):

                detected = True
                self.cooldown = 200
                self.warning_count = 0

        return detected


# =========================================================
# CUSUM INCREMENTAL DETECTOR V3
# =========================================================

class IncrementalDetectorV3:

    def __init__(self):

        self.baseline_errors = []

        self.baseline_block_rates = []

        self.current_block_errors = []

        self.baseline_rate = None
        self.block_std = None

        self.reference_value = None
        self.control_limit = None

        self.cusum = 0.0

        self.calibrated = False

        self.cooldown = 0

        self.total_alerts = 0

    def calibrate(self):

        rates = np.asarray(
            self.baseline_block_rates,
            dtype=float
        )

        self.baseline_rate = float(
            np.mean(rates)
        )

        estimated_std = float(
            np.std(rates, ddof=1)
        ) if len(rates) > 1 else 0.0

        self.block_std = max(
            estimated_std,
            MINIMUM_STD
        )

        self.reference_value = (
            CUSUM_K_MULTIPLIER * self.block_std
        )

        self.control_limit = (
            CUSUM_H_MULTIPLIER * self.block_std
        )

        self.calibrated = True

    def update(self, error, record):

        # Collect baseline in complete blocks.

        if INITIAL_SIZE <= record < BASELINE_END:

            self.current_block_errors.append(error)

            if len(self.current_block_errors) == BLOCK_SIZE:

                block_rate = float(
                    np.mean(self.current_block_errors)
                )

                self.baseline_block_rates.append(
                    block_rate
                )

                self.current_block_errors = []

                if record == BASELINE_END - 1:

                    self.calibrate()

            return {
                "drift_detected": False,
                "block_error_rate": None,
                "cusum": self.cusum,
                "control_limit": self.control_limit
            }

        if not self.calibrated:

            return {
                "drift_detected": False,
                "block_error_rate": None,
                "cusum": self.cusum,
                "control_limit": self.control_limit
            }

        # Collect post-baseline records.

        self.current_block_errors.append(error)

        if len(self.current_block_errors) < BLOCK_SIZE:

            return {
                "drift_detected": False,
                "block_error_rate": None,
                "cusum": self.cusum,
                "control_limit": self.control_limit
            }

        block_rate = float(
            np.mean(self.current_block_errors)
        )

        self.current_block_errors = []

        # One-sided CUSUM:
        # Accumulate sustained increases in error rate.

        excess = (
            block_rate
            - self.baseline_rate
            - self.reference_value
        )

        self.cusum = max(
            0.0,
            self.cusum + excess
        )

        detected = False

        if self.cooldown > 0:

            self.cooldown -= 1

        elif self.cusum > self.control_limit:

            detected = True

            self.total_alerts += 1

            self.cusum = 0.0

            self.cooldown = COOLDOWN_BLOCKS

        return {
            "drift_detected": detected,
            "block_error_rate": block_rate,
            "cusum": self.cusum,
            "control_limit": self.control_limit
        }


# =========================================================
# EVALUATE ONE SEED
# =========================================================

def evaluate_seed(seed):

    print("\n" + "=" * 65)
    print("INCREMENTAL DETECTOR V3 | SEED:", seed)
    print("=" * 65)

    filepath = os.path.join(
        PROJECT_ROOT,
        "data",
        "raw",
        "scenarios",
        f"seed_{seed}",
        "incremental_drift_dataset.csv"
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

    v2 = IncrementalDetectorV2()

    v3 = IncrementalDetectorV3()

    detector_names = [
        "ADWIN",
        "Page_Hinkley",
        "DDM",
        "DriftGuard_Hybrid",
        "DriftGuard_Incremental_V2",
        "DriftGuard_Incremental_V3"
    ]

    events = {
        name: []
        for name in detector_names
    }

    previous = {
        name: False
        for name in detector_names
    }

    actual = []
    predicted = []

    monitoring = []

    start_time = time.time()

    for record in range(INITIAL_SIZE, len(data)):

        current_X = X[record].reshape(1, -1)

        current_y = int(y[record])

        # Predict before learning.

        prediction = int(
            model.predict(current_X)[0]
        )

        error = int(
            prediction != current_y
        )

        actual.append(current_y)

        predicted.append(prediction)

        # Existing detectors.

        signals = detectors.update(error)

        hybrid_result = hybrid.update(signals)

        # V2 and V3.

        v2_alert = v2.update(
            error,
            record
        )

        v3_result = v3.update(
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
            ),

            "DriftGuard_Incremental_V3": bool(
                v3_result["drift_detected"]
            )
        }

        # Rising-edge event recording.

        for name in detector_names:

            current = current_signals[name]

            if current and not previous[name]:

                events[name].append(record)

            previous[name] = current

        monitoring.append({

            "Seed": seed,

            "Record": record,

            "Error": error,

            "V3_Block_Error_Rate":
                v3_result["block_error_rate"],

            "V3_CUSUM":
                v3_result["cusum"],

            "V3_Control_Limit":
                v3_result["control_limit"],

            "V3_Alert":
                v3_result["drift_detected"]

        })

        # Update model after detection.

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

    for name in detector_names:

        alerts = events[name]

        false_alarms = sum(
            event < DRIFT_ONSET
            for event in alerts
        )

        valid_alerts = [
            event
            for event in alerts
            if event >= DRIFT_ONSET
        ]

        first_detection = (
            min(valid_alerts)
            if valid_alerts
            else None
        )

        delay = (
            first_detection - DRIFT_ONSET
            if first_detection is not None
            else np.nan
        )

        results.append({

            "Seed": seed,

            "Detector": name,

            "Total_Alerts": len(alerts),

            "False_Alarms": false_alarms,

            "Drift_Detected": (
                "Yes"
                if first_detection is not None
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
        f"F1: {f1:.4f} | "
        f"Runtime: {runtime:.2f}s"
    )

    return results, monitoring


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 65)

    print("DRIFTGUARD INCREMENTAL DETECTOR V3 - CUSUM")

    print("=" * 65)

    all_results = []

    all_monitoring = []

    for seed in SEEDS:

        results, monitoring = evaluate_seed(seed)

        all_results.extend(results)

        all_monitoring.extend(monitoring)

    results_df = pd.DataFrame(all_results)

    summary_df = (

        results_df

        .groupby("Detector")

        .agg(

            Average_Alerts=(
                "Total_Alerts",
                "mean"
            ),

            Average_False_Alarms=(
                "False_Alarms",
                "mean"
            ),

            Detection_Rate=(
                "Drift_Detected",
                lambda x: (x == "Yes").mean() * 100
            ),

            Average_Delay=(
                "Detection_Delay",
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

    output_folder = os.path.join(
        PROJECT_ROOT,
        "experiments"
    )

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    results_df.to_csv(
        os.path.join(
            output_folder,
            "incremental_detection_v3_results.csv"
        ),
        index=False
    )

    summary_df.to_csv(
        os.path.join(
            output_folder,
            "incremental_detection_v3_summary.csv"
        ),
        index=False
    )

    pd.DataFrame(all_monitoring).to_csv(
        os.path.join(
            output_folder,
            "incremental_detection_v3_monitoring.csv"
        ),
        index=False
    )

    print("\n" + "=" * 65)

    print("V3 PERFORMANCE SUMMARY")

    print("=" * 65)

    print(
        summary_df.to_string(index=False)
    )

    print("\nFiles saved:")

    print(
        "experiments/incremental_detection_v3_results.csv"
    )

    print(
        "experiments/incremental_detection_v3_summary.csv"
    )

    print(
        "experiments/incremental_detection_v3_monitoring.csv"
    )

    print("\nINCREMENTAL DETECTOR V3 COMPLETED!")


if __name__ == "__main__":

    main()
