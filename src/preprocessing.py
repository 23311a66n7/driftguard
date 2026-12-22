
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Step 1: Load dataset
data = pd.read_csv("data/raw/drift_dataset.csv")

print("Original Dataset Shape:", data.shape)

# Step 2: Separate features and target
X = data.drop(columns=["target", "true_drift"])
y = data["target"]

# Step 3: Check missing values
print("\nMissing Values:")
print(X.isnull().sum())

# Step 4: Create scaler
scaler = StandardScaler()

# Step 5: Fit scaler on the initial reference period only
initial_size = 1000
scaler.fit(X.iloc[:initial_size])

# Step 6: Transform all features using the same scaler
X_scaled = scaler.transform(X)

# Step 7: Create processed dataset
processed_data = pd.DataFrame(
    X_scaled,
    columns=X.columns
)

processed_data["target"] = y.values
processed_data["true_drift"] = data["true_drift"].values

# Step 8: Save processed dataset
os.makedirs("data/processed", exist_ok=True)

processed_data.to_csv(
    "data/processed/processed_dataset.csv",
    index=False
)

# Step 9: Save scaler
joblib.dump(scaler, "models/scaler.pkl")

print("\nPreprocessing completed successfully!")
print("Processed Dataset Shape:", processed_data.shape)
print("Processed dataset saved!")
print("Scaler saved!")
