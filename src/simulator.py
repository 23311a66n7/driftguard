
import numpy as np
import pandas as pd
import os


def generate_drift_data(
    n_samples=10000,
    random_state=42
):

    # STEP 1: Generate random input features

    rng = np.random.default_rng(random_state)

    X = rng.normal(
        0, 1, (n_samples, 4)
    )

    # STEP 2: Create target variable

    y = np.zeros(n_samples, dtype=int)

    # STEP 3: Define the drift location

    drift_point = n_samples // 2

    # STEP 4: Old concept

    old_signal = (
        X[:, 0] + X[:, 1] - X[:, 2]
    )

    # STEP 5: New concept

    new_signal = (
        X[:, 2] + X[:, 3] - X[:, 0]
    )

    # STEP 6: Generate targets before drift

    y[:drift_point] = (
        old_signal[:drift_point] > 0
    ).astype(int)

    # STEP 7: Generate targets after drift

    y[drift_point:] = (
        new_signal[drift_point:] > 0
    ).astype(int)

    # STEP 8: Create DataFrame

    df = pd.DataFrame(
        X,
        columns=[
            "feature_1",
            "feature_2",
            "feature_3",
            "feature_4"
        ]
    )

    # STEP 9: Add target column

    df["target"] = y

    # STEP 10: Mark actual drift location

    df["true_drift"] = 0

    df.loc[
        drift_point:,
        "true_drift"
    ] = 1

    return df


# Main execution

if __name__ == "__main__":

    print("Generating DriftGuard dataset...")

    data = generate_drift_data()

    print("\nFirst five records:")

    print(data.head())

    print("\nDataset information:")

    print(data.info())

    print("\nDataset shape:")

    print(data.shape)

    print("\nDrift starts at record:")

    print(len(data) // 2)

    # Create output directory

    os.makedirs("data/raw", exist_ok=True)

    # Save dataset

    data.to_csv(
        "data/raw/drift_dataset.csv",
        index=False
    )

    print("\nDataset saved successfully!")

    print(
        "Location: data/raw/drift_dataset.csv"
    )
