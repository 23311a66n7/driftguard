
import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load the generated dataset
data = pd.read_csv("data/raw/drift_dataset.csv")

# Step 2: Display the first five records
print("\nFIRST FIVE RECORDS")
print(data.head().to_string(index=False))

# Step 3: Display dataset information
print("\nDATASET INFORMATION")
data.info()

# Step 4: Check dataset dimensions
print("\nDATASET SHAPE")
print(data.shape)

# Step 5: Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Step 6: Check target distribution
print("\nTARGET DISTRIBUTION")
print(data["target"].value_counts())

# Step 7: Check drift distribution
print("\nDRIFT DISTRIBUTION")
print(data["true_drift"].value_counts())

# Step 8: Calculate target rate in each half
first_half = data.iloc[:5000]
second_half = data.iloc[5000:]

print("\nTARGET RATE BEFORE DRIFT")
print(first_half["target"].mean())

print("\nTARGET RATE AFTER DRIFT")
print(second_half["target"].mean())

# Step 9: Visualize the target changes
plt.figure(figsize=(10, 5))

plt.plot(
    data.index,
    data["target"].rolling(window=200).mean()
)

plt.axvline(
    x=5000,
    color="red",
    linestyle="--",
    label="Concept Drift Point"
)

plt.title("DriftGuard - Concept Drift Visualization")
plt.xlabel("Data Records")
plt.ylabel("Rolling Target Average")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
