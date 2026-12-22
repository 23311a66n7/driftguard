
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score

# Step 1: Load processed dataset
data = pd.read_csv("data/processed/processed_dataset.csv")

# Step 2: Separate input features and target
X = data.drop(columns=["target", "true_drift"])
y = data["target"]

# Step 3: Convert data into NumPy arrays
X = X.to_numpy()
y = y.to_numpy()

# Step 4: Create the online machine-learning model
model = SGDClassifier(
    loss="log_loss",
    random_state=42,
    learning_rate="optimal"
)

# Step 5: Define training settings
initial_size = 1000
batch_size = 500
classes = np.array([0, 1])

print("DRIFTGUARD ONLINE MODEL TRAINING")
print("--------------------------------")

# Step 6: Train on the initial reference batch
model.partial_fit(
    X[:initial_size],
    y[:initial_size],
    classes=classes
)

print("Initial training completed!")
print("Initial training records:", initial_size)

# Step 7: Evaluate incoming batches before learning from them
all_actual = []
all_predictions = []

for start in range(initial_size, len(X), batch_size):

    end = min(start + batch_size, len(X))

    X_batch = X[start:end]
    y_batch = y[start:end]

    # Predict before updating the model
    predictions = model.predict(X_batch)

    all_actual.extend(y_batch)
    all_predictions.extend(predictions)

    # Learn from the current batch after prediction
    model.partial_fit(X_batch, y_batch)

    print(
        f"Processed records {start} to {end - 1}"
    )

# Step 8: Calculate evaluation metrics
accuracy = accuracy_score(
    all_actual,
    all_predictions
)

f1 = f1_score(
    all_actual,
    all_predictions,
    zero_division=0
)

print("\nMODEL EVALUATION")
print("----------------")
print("Accuracy:", round(accuracy, 4))
print("F1 Score:", round(f1, 4))

# Step 9: Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/online_model.pkl")

print("\nOnline model saved successfully!")
print("Location: models/online_model.pkl")
