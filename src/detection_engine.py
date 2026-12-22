
import pandas as pd
import numpy as np
import joblib

from drift_detectors import DriftDetectors

# Step 1: Load dataset
data = pd.read_csv("data/processed/processed_dataset.csv")

# Step 2: Separate features, target and ground truth
X = data.drop(columns=["target", "true_drift"]).to_numpy()
y = data["target"].to_numpy()
true_drift = data["true_drift"].to_numpy()

# Step 3: Load trained model
model = joblib.load("models/online_model.pkl")

# Step 4: Initialize detectors
detectors = DriftDetectors()

# Step 5: Set batch size
initial_size = 1000
batch_size = 100

detection_records = []

print("DRIFTGUARD DETECTION ENGINE")
print("---------------------------")

# Step 6: Process incoming data
for start in range(initial_size, len(X), batch_size):

    end = min(start + batch_size, len(X))

    X_batch = X[start:end]
    y_batch = y[start:end]

    # Predict incoming records
    predictions = model.predict(X_batch)

    # Calculate prediction errors
    errors = (predictions != y_batch).astype(int)

    # Update the drift detectors
    for i, error in enumerate(errors):

        results = detectors.update(int(error))

        record_number = start + i

        if any(results.values()):

            detection_records.append({
                "record": record_number,
                "ADWIN": results["ADWIN"],
                "Page_Hinkley": results["Page_Hinkley"],
                "DDM": results["DDM"],
                "true_drift": int(true_drift[record_number])
            })

            print(
                f"Detection at record {record_number}: {results}"
            )

    # Update model after the batch has been evaluated
    model.partial_fit(X_batch, y_batch)

# Step 7: Save detection results
results_df = pd.DataFrame(detection_records)

results_df.to_csv(
    "data/processed/detection_results.csv",
    index=False
)

print("\nDetection process completed!")
print("Total detection events:", len(results_df))
print("Results saved to data/processed/detection_results.csv")
