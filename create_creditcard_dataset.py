
import numpy as np
import pandas as pd

# Create a random number generator
rng = np.random.default_rng(42)

# Number of synthetic transactions
n = 5000

# Generate transaction features
transaction_amount = rng.lognormal(
    mean=4.0,
    sigma=1.0,
    size=n
).round(2)

transaction_hour = rng.integers(0, 24, size=n)

distance_from_home = rng.exponential(
    scale=50,
    size=n
).round(2)

international = rng.choice(
    ["Yes", "No"],
    size=n,
    p=[0.15, 0.85]
)

merchant_risk = rng.uniform(0, 1, size=n).round(3)

failed_attempts = rng.integers(0, 6, size=n)

# Calculate synthetic fraud probability
score = (
    -4.0
    + transaction_amount / 700
    + distance_from_home / 150
    + (international == "Yes") * 1.2
    + merchant_risk * 1.8
    + failed_attempts * 0.55
)

probability = 1 / (1 + np.exp(-score))

# Generate target labels
fraud = rng.binomial(1, probability, size=n)

fraud_labels = np.where(
    fraud == 1,
    "Fraud",
    "Legitimate"
)

# Create dataset
df = pd.DataFrame({
    "Transaction_Amount": transaction_amount,
    "Transaction_Hour": transaction_hour,
    "Distance_From_Home": distance_from_home,
    "International": international,
    "Merchant_Risk": merchant_risk,
    "Failed_Attempts": failed_attempts,
    "Fraud": fraud_labels
})

# Save dataset
df.to_csv("credit_card_fraud_dataset.csv", index=False)

print("CREDIT CARD FRAUD DATASET CREATED!")
print("----------------------------------")
print("Total Transactions:", len(df))
print("\nFraud Distribution:")
print(df["Fraud"].value_counts())
print("\nFirst 5 Records:")
print(df.head())
print("\nDataset saved successfully!")
