
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score

from drift_detectors import DriftDetectors
from hybrid_detector import HybridDriftDetector


# -------------------------------------------------
# STEP 1: LOAD DATA
# -------------------------------------------------

data = pd.read_csv("data/processed/processed_dataset.csv")

X = data.drop(
    columns=["target", "true_drift"]
).to_numpy()

y = data["target"].to_numpy()

# Ground truth is used ONLY for final evaluation.
true_drift = data["true_drift"].to_numpy()


# -------------------------------------------------
# STEP 2: INITIALIZE MODEL
# -------------------------------------------------

initial_size = 1000
batch_size = 100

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


# -------------------------------------------------
# STEP 3: INITIALIZE DETECTORS
# -------------------------------------------------

individual_detectors = DriftDetectors()

hybrid_detector = HybridDriftDetector(
    calibration_size=100
)


# -------------------------------------------------
# STEP 4: PREPARE RESULT STORAGE
# -------------------------------------------------

monitoring_records = []
detection_events = []

all_actual = []
all_predictions = []

previous_hybrid_state = False

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("\nDRIFTGUARD INTEGRATED ENGINE")
print("--------------------------------")


# -------------------------------------------------
# STEP 5: PROCESS INCOMING DATA
# -------------------------------------------------

for start in range(initial_size, len(X), batch_size):

    end = min(start + batch_size, len(X))

    X_batch = X[start:end]
    y_batch = y[start:end]

    # Predict BEFORE training on the current batch
    predictions = model.predict(X_batch)

    batch_errors = (predictions != y_batch).astype(int)

    all_actual.extend(y_batch)
    all_predictions.extend(predictions)

    # Monitor each prediction error
    for i, error in enumerate(batch_errors):

        record_number = start + i

        # Individual detector signals
        signals = individual_detectors.update(
            int(error)
        )

        # Hybrid detector result
        hybrid_result = hybrid_detector.update(
            signals
        )

        current_state = hybrid_result["drift_detected"]

        # Store every monitored record
        monitoring_records.append({
            "record": record_number,
            "prediction": int(predictions[i]),
            "actual": int(y_batch[i]),
            "error": int(error),
            "ADWIN": signals["ADWIN"],
            "Page_Hinkley": signals["Page_Hinkley"],
            "DDM": signals["DDM"],
            "hybrid_score": hybrid_result["hybrid_score"],
            "threshold": hybrid_result["threshold"],
            "hybrid_drift": current_state,
            "true_drift": int(true_drift[record_number])
        })

        # Record the beginning of a hybrid alert
        if current_state and not previous_hybrid_state:

            event = {
                "record": record_number,
                "hybrid_score": hybrid_result["hybrid_score"],
                "threshold": hybrid_result["threshold"],
                "true_drift": int(true_drift[record_number])
            }

            detection_events.append(event)

            print("\nHYBRID DRIFT ALERT!")
            print("Record:", record_number)
            print("Hybrid score:", hybrid_result["hybrid_score"])
            print("Threshold:", hybrid_result["threshold"])

        previous_hybrid_state = current_state

    # Update the model AFTER evaluating the batch
    model.partial_fit(X_batch, y_batch)

    print(
        f"Processed records {start} to {end - 1}"
    )


# -------------------------------------------------
# STEP 6: EVALUATE ONLINE PREDICTIONS
# -------------------------------------------------

accuracy = accuracy_score(
    all_actual,
    all_predictions
)

f1 = f1_score(
    all_actual,
    all_predictions,
    zero_division=0
)


# -------------------------------------------------
# STEP 7: SAVE RESULTS
# -------------------------------------------------

monitoring_df = pd.DataFrame(monitoring_records)
events_df = pd.DataFrame(detection_events)

monitoring_df.to_csv(
    "data/processed/stream_monitoring.csv",
    index=False
)

events_df.to_csv(
    "data/processed/hybrid_detection_events.csv",
    index=False
)

joblib.dump(
    model,
    "models/integrated_online_model.pkl"
)


# -------------------------------------------------
# STEP 8: DISPLAY SUMMARY
# -------------------------------------------------

print("\nDRIFTGUARD FINAL SUMMARY")
print("--------------------------------")

print("Online Accuracy:", round(accuracy, 4))
print("Online F1 Score:", round(f1, 4))

print("Total monitored records:", len(monitoring_df))
print("Hybrid detection events:", len(events_df))

print("\nFiles saved successfully:")
print("1. stream_monitoring.csv")
print("2. hybrid_detection_events.csv")
print("3. integrated_online_model.pkl")

print("\nDriftGuard integration completed!")
