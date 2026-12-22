
import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

OUTPUT_FOLDER = os.path.join(
    PROJECT_ROOT, "data", "raw", "scenarios"
)

N_SAMPLES = 10000

RANDOM_SEEDS = [21, 42, 63, 84, 105]


def generate_features(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (N_SAMPLES, 4))
    return X, rng


def calculate_concepts(X):
    old_signal = X[:, 0] + X[:, 1] - X[:, 2]
    new_signal = X[:, 2] + X[:, 3] - X[:, 0]

    old_y = (old_signal > 0).astype(int)
    new_y = (new_signal > 0).astype(int)

    return old_y, new_y


def save_dataset(X, y, scenario_name, drift_info, folder):

    os.makedirs(folder, exist_ok=True)

    df = pd.DataFrame(
        X,
        columns=[
            "feature_1",
            "feature_2",
            "feature_3",
            "feature_4"
        ]
    )

    df["target"] = y
    df["true_drift"] = drift_info

    filepath = os.path.join(
        folder,
        scenario_name + "_dataset.csv"
    )

    df.to_csv(filepath, index=False)

    print(
        f"  {scenario_name}: {df.shape} | "
        f"Changed-concept records: {int(drift_info.sum())}"
    )

    return df


def generate_sudden_drift(X, old_y, new_y, folder):

    drift_point = 5000

    y = old_y.copy()
    y[drift_point:] = new_y[drift_point:]

    drift_info = np.zeros(N_SAMPLES, dtype=int)
    drift_info[drift_point:] = 1

    return save_dataset(
        X, y, "sudden_drift", drift_info, folder
    )


def generate_gradual_drift(X, old_y, new_y, rng, folder):

    transition_start = 4000
    transition_end = 6000

    y = old_y.copy()
    drift_info = np.zeros(N_SAMPLES, dtype=int)

    for i in range(N_SAMPLES):

        if i < transition_start:
            probability_new = 0

        elif i >= transition_end:
            probability_new = 1

        else:
            probability_new = (
                (i - transition_start)
                / (transition_end - transition_start)
            )

        if rng.random() < probability_new:
            y[i] = new_y[i]
        else:
            y[i] = old_y[i]

        if probability_new >= 0.5:
            drift_info[i] = 1

    return save_dataset(
        X, y, "gradual_drift", drift_info, folder
    )


def generate_incremental_drift(X, folder):

    old_signal = X[:, 0] + X[:, 1] - X[:, 2]
    new_signal = X[:, 2] + X[:, 3] - X[:, 0]

    transition_start = 3000
    transition_end = 7000

    y = np.zeros(N_SAMPLES, dtype=int)
    drift_info = np.zeros(N_SAMPLES, dtype=int)

    for i in range(N_SAMPLES):

        if i < transition_start:
            alpha = 0

        elif i >= transition_end:
            alpha = 1

        else:
            alpha = (
                (i - transition_start)
                / (transition_end - transition_start)
            )

        combined_signal = (
            (1 - alpha) * old_signal[i]
            + alpha * new_signal[i]
        )

        y[i] = int(combined_signal > 0)

        if alpha >= 0.5:
            drift_info[i] = 1

    return save_dataset(
        X, y, "incremental_drift", drift_info, folder
    )


def generate_recurring_drift(X, old_y, new_y, folder):

    y = old_y.copy()
    drift_info = np.zeros(N_SAMPLES, dtype=int)

    y[2500:5000] = new_y[2500:5000]
    y[5000:7500] = old_y[5000:7500]
    y[7500:] = new_y[7500:]

    drift_info[2500:5000] = 1
    drift_info[7500:] = 1

    return save_dataset(
        X, y, "recurring_drift", drift_info, folder
    )


def generate_all_scenarios(seed):

    print("\n" + "=" * 60)
    print("GENERATING DATASETS FOR SEED:", seed)
    print("=" * 60)

    X, rng = generate_features(seed)
    old_y, new_y = calculate_concepts(X)

    # Each seed gets its own folder.
    seed_folder = os.path.join(
        OUTPUT_FOLDER,
        f"seed_{seed}"
    )

    generate_sudden_drift(
        X, old_y, new_y, seed_folder
    )

    generate_gradual_drift(
        X, old_y, new_y, rng, seed_folder
    )

    generate_incremental_drift(
        X, seed_folder
    )

    generate_recurring_drift(
        X, old_y, new_y, seed_folder
    )

    print("Saved in:", seed_folder)


def main():

    print("=" * 60)
    print("DRIFTGUARD MULTI-SEED SCENARIO GENERATOR")
    print("=" * 60)

    for seed in RANDOM_SEEDS:
        generate_all_scenarios(seed)

    print("\n" + "=" * 60)
    print("ALL MULTI-SEED DATASETS GENERATED!")
    print("Total datasets:", len(RANDOM_SEEDS) * 4)
    print("=" * 60)


if __name__ == "__main__":
    main()
