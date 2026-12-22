
import sys
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier

# --------------------------------------------------
# 1. PROJECT PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from src.drift_detectors import DriftDetectors
from src.hybrid_detector import HybridDriftDetector


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("Loading DriftGuard dataset...")

data_path = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "processed_dataset.csv"
)

data = pd.read_csv(data_path)

X = data.drop(
    columns=["target", "true_drift"]
).to_numpy()

y = data["target"].to_numpy()

true_drift = data["true_drift"].to_numpy()

drift_positions = np.where(true_drift == 1)[0]

if len(drift_positions) == 0:
    raise ValueError("No drift point found in the dataset.")

drift_point = int(drift_positions[0])

print("Dataset loaded successfully!")
print("Total records:", len(data))
print("Actual drift point:", drift_point)


# --------------------------------------------------
# 3. INITIAL MODEL TRAINING
# --------------------------------------------------

initial_size = 1000

model = SGDClassifier(
    loss="log_loss",
    random_state=42,
    learning_rate="optimal"
)

model.partial_fit(
    X[:initial_size],
    y[:initial_size],
    classes=np.array([0, 1])
)

print("Initial model training completed!")


# --------------------------------------------------
# 4. INITIALIZE DETECTORS
# --------------------------------------------------

detectors = DriftDetectors()

hybrid = HybridDriftDetector(
    calibration_size=100
)

detector_names = [
    "ADWIN",
    "Page_Hinkley",
    "DDM",
    "DriftGuard_Hybrid"
]

previous_state = {
    name: False for name in detector_names
}

detection_events = {
    name: [] for name in detector_names
}

signal_counts = {
    name: 0 for name in detector_names
}

monitoring_records = []


# --------------------------------------------------
# 5. PROCESS DATA STREAM
# --------------------------------------------------

print("\nStarting detector comparison...")

for record in range(initial_size, len(X)):

    current_X = X[record:record + 1]
    current_y = y[record:record + 1]

    # Predict before updating the model
    prediction = model.predict(current_X)

    error = int(prediction[0] != current_y[0])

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

    # Count detector signals
    for name, signal in all_signals.items():

        if signal:
            signal_counts[name] += 1

    # Record alert events only when signal changes
    for name, current_state in all_signals.items():

        if current_state and not previous_state[name]:

            detection_events[name].append(record)

        previous_state[name] = current_state

    # Store monitoring information
    monitoring_records.append({
        "record": record,
        "error": error,
        "ADWIN": all_signals["ADWIN"],
        "Page_Hinkley": all_signals["Page_Hinkley"],
        "DDM": all_signals["DDM"],
        "hybrid_score": hybrid_result["hybrid_score"],
        "hybrid_threshold": hybrid_result["threshold"],
        "hybrid_alert": all_signals["DriftGuard_Hybrid"]
    })

    # Detailed debugging around actual drift
    if 5025 <= record <= 5085:

        print("\n--- DRIFT DEBUG INFORMATION ---")

        print("Record:", record)
        print("Error:", error)
        print("Signals:", signals)

        print(
            "Hybrid score:",
            hybrid_result["hybrid_score"]
        )

        print(
            "Threshold:",
            hybrid_result["threshold"]
        )

        print(
            "Weights:",
            hybrid_result["weights"]
        )

        print(
            "Hybrid alert:",
            hybrid_result["drift_detected"]
        )

    # Update model after prediction and detection
    model.partial_fit(current_X, current_y)

    if (record + 1 - initial_size) % 1000 == 0:

        print(
            "Processed records:",
            record + 1
        )


# --------------------------------------------------
# 6. TOTAL DETECTOR SIGNAL COUNTS
# --------------------------------------------------

print("\n===================================")
print("TOTAL DETECTOR SIGNAL COUNTS")
print("===================================")

for name, count in signal_counts.items():

    print(name, ":", count)


# --------------------------------------------------
# 7. CALCULATE COMPARISON METRICS
# --------------------------------------------------

results = []

for name in detector_names:

    events = detection_events[name]

    false_alarms = [
        event for event in events
        if event < drift_point
    ]

    valid_detections = [
        event for event in events
        if event >= drift_point
    ]

    if len(valid_detections) > 0:

        first_detection = min(valid_detections)

        detection_delay = (
            first_detection - drift_point
        )

        detected = "Yes"

    else:

        first_detection = None
        detection_delay = None
        detected = "No"

    results.append({
        "Detector": name,
        "Total Alert Events": len(events),
        "False Alarms Before Drift": len(false_alarms),
        "Drift Detected": detected,
        "First Detection Record": first_detection,
        "Detection Delay": detection_delay
    })


# --------------------------------------------------
# 8. DISPLAY FINAL RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n===================================")
print("DRIFTGUARD DETECTOR COMPARISON")
print("===================================")

print(results_df.to_string(index=False))


# --------------------------------------------------
# 9. SAVE EXPERIMENT RESULTS
# --------------------------------------------------

experiments_dir = os.path.join(
    PROJECT_ROOT,
    "experiments"
)

os.makedirs(experiments_dir, exist_ok=True)

results_path = os.path.join(
    experiments_dir,
    "detector_comparison_results.csv"
)

monitoring_path = os.path.join(
    experiments_dir,
    "detector_comparison_monitoring.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

monitoring_df = pd.DataFrame(monitoring_records)

monitoring_df.to_csv(
    monitoring_path,
    index=False
)

print("\nExperiment completed successfully!")

print(
    "Results saved to:",
    results_path
)

print(
    "Monitoring data saved to:",
    monitoring_path
)
