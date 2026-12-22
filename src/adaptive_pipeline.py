
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score

from drift_detectors import DriftDetectors
from hybrid_detector import HybridDriftDetector
from severity_engine import SeverityEngine
from adaptation_engine import AdaptationEngine


# -----------------------------------------
# STEP 1: LOAD DATA
# -----------------------------------------

data = pd.read_csv("data/processed/processed_dataset.csv")

X = data.drop(
    columns=["target", "true_drift"]
).to_numpy()

y = data["target"].to_numpy()

# Ground truth is reserved for evaluation.
true_drift = data["true_drift"].to_numpy()


# -----------------------------------------
# STEP 2: INITIAL MODEL TRAINING
# -----------------------------------------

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


# -----------------------------------------
# STEP 3: INITIALIZE ALL MODULES
# -----------------------------------------

detectors = DriftDetectors()

hybrid = HybridDriftDetector(
    calibration_size=100
)

severity_engine = SeverityEngine()

adaptation_engine = AdaptationEngine()


# -----------------------------------------
# STEP 4: PREPARE STORAGE
# -----------------------------------------

monitoring_records = []
adaptation_records = []

recent_errors = []

previous_alert = False

all_actual = []
all_predictions = []

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("\nDRIFTGUARD ADAPTIVE PIPELINE")
print("--------------------------------")


# -----------------------------------------
# STEP 5: PROCESS STREAM
# -----------------------------------------

for record in range(initial_size, len(X)):

    current_X = X[record:record + 1]
    current_y = y[record:record + 1]

    # Predict before learning from this record
    prediction = model.predict(current_X)

    error = int(prediction[0] != current_y[0])

    all_actual.append(int(current_y[0]))
    all_predictions.append(int(prediction[0]))

    recent_errors.append(error)

    # Keep the latest 100 prediction errors
    if len(recent_errors) > 100:
        recent_errors.pop(0)

    error_rate = float(np.mean(recent_errors))

    # Update individual detectors
    signals = detectors.update(error)

    # Combine detector signals
    hybrid_result = hybrid.update(signals)

    current_alert = hybrid_result["drift_detected"]

    severity_result = None
    adaptation_result = None

    # -------------------------------------
    # STEP 6: HANDLE A NEW HYBRID ALERT
    # -------------------------------------

    if current_alert and not previous_alert:

        severity_result = severity_engine.estimate_severity(
            hybrid_score=hybrid_result["hybrid_score"],
            threshold=hybrid_result["threshold"],
            error_rate=error_rate
        )

        severity_level = severity_result["severity_level"]

        # Use recent chronological records
        recent_start = max(initial_size, record - 99)

        training_start = max(0, record - 499)

        recent_X = X[recent_start:record + 1]
        recent_y = y[recent_start:record + 1]

        training_X = X[training_start:record + 1]
        training_y = y[training_start:record + 1]

        # Select and execute adaptation strategy
        model, adaptation_result = adaptation_engine.adapt_model(
            model=model,
            recent_X=recent_X,
            recent_y=recent_y,
            training_window_X=training_X,
            training_window_y=training_y,
            severity_level=severity_level
        )

        adaptation_records.append({
            "record": record,
            "hybrid_score": hybrid_result["hybrid_score"],
            "severity_score": severity_result["severity_score"],
            "severity_level": severity_level,
            "strategy": adaptation_result["strategy"],
            "error_rate": round(error_rate, 4),
            "true_drift": int(true_drift[record])
        })

        print("\nDRIFT ALERT")
        print("Record:", record)
        print("Severity:", severity_level)
        print("Severity score:", severity_result["severity_score"])
        print("Action:", adaptation_result["strategy"])

    # -------------------------------------
    # STEP 7: NORMAL ONLINE LEARNING
    # -------------------------------------

    # If a medium or high adaptation already
    # trained the model on recent records,
    # do not immediately train on this record again.

    adapted = (
        adaptation_result is not None
        and adaptation_result["strategy"] in [
            "INCREMENTAL_UPDATE",
            "FULL_RETRAINING"
        ]
    )

    if not adapted and not (
        current_alert and not previous_alert
    ):
        model.partial_fit(current_X, current_y)

    previous_alert = current_alert

    # -------------------------------------
    # STEP 8: SAVE MONITORING INFORMATION
    # -------------------------------------

    monitoring_records.append({
        "record": record,
        "prediction": int(prediction[0]),
        "actual": int(current_y[0]),
        "error": error,
        "error_rate": round(error_rate, 4),
        "ADWIN": signals["ADWIN"],
        "Page_Hinkley": signals["Page_Hinkley"],
        "DDM": signals["DDM"],
        "hybrid_score": hybrid_result["hybrid_score"],
        "threshold": hybrid_result["threshold"],
        "hybrid_drift": current_alert,
        "true_drift": int(true_drift[record])
    })

    if (record + 1 - initial_size) % 1000 == 0:
        print("Processed records:", record + 1)


# -----------------------------------------
# STEP 9: EVALUATE PREDICTIONS
# -----------------------------------------

accuracy = accuracy_score(
    all_actual,
    all_predictions
)

f1 = f1_score(
    all_actual,
    all_predictions,
    zero_division=0
)


# -----------------------------------------
# STEP 10: SAVE OUTPUT FILES
# -----------------------------------------

monitoring_df = pd.DataFrame(monitoring_records)

adaptation_df = pd.DataFrame(adaptation_records)

monitoring_df.to_csv(
    "data/processed/adaptive_monitoring.csv",
    index=False
)

adaptation_df.to_csv(
    "data/processed/adaptation_history.csv",
    index=False
)

joblib.dump(
    model,
    "models/final_adaptive_model.pkl"
)


# -----------------------------------------
# STEP 11: FINAL SUMMARY
# -----------------------------------------

print("\nDRIFTGUARD FINAL RESULTS")
print("--------------------------------")

print("Online Accuracy:", round(accuracy, 4))
print("Online F1 Score:", round(f1, 4))

print("Monitored records:", len(monitoring_df))
print("Adaptation decisions:", len(adaptation_df))

print("\nGenerated files:")
print("adaptive_monitoring.csv")
print("adaptation_history.csv")
print("final_adaptive_model.pkl")

print("\nDriftGuard adaptive pipeline completed!")
