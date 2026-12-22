
import os
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------------------
# PROJECT PATHS
# -----------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_PATH = os.path.join(
    PROJECT_ROOT,
    "experiments",
    "adaptation_comparison_results.csv"
)

MONITORING_PATH = os.path.join(
    PROJECT_ROOT,
    "experiments",
    "adaptation_comparison_monitoring.csv"
)

FIGURE_FOLDER = os.path.join(
    PROJECT_ROOT,
    "experiments",
    "figures"
)

os.makedirs(FIGURE_FOLDER, exist_ok=True)


# -----------------------------------------
# LOAD DATA
# -----------------------------------------

print("=" * 60)
print("DRIFTGUARD PERFORMANCE VISUALIZATION")
print("=" * 60)

results = pd.read_csv(RESULTS_PATH)
monitoring = pd.read_csv(MONITORING_PATH)

print("\nComparison results loaded successfully.")
print("Monitoring data loaded successfully.")

print("\nStrategies:")
print(results["Strategy"].tolist())


# -----------------------------------------
# GRAPH 1: ACCURACY COMPARISON
# -----------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results["Strategy"],
    results["Accuracy"]
)

plt.title("Accuracy Comparison of Adaptation Strategies")
plt.xlabel("Adaptation Strategy")
plt.ylabel("Accuracy")

plt.ylim(0, 1)
plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_FOLDER, "accuracy_comparison.png")
)

plt.show()


# -----------------------------------------
# GRAPH 2: F1 SCORE COMPARISON
# -----------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results["Strategy"],
    results["F1_Score"]
)

plt.title("F1-Score Comparison of Adaptation Strategies")
plt.xlabel("Adaptation Strategy")
plt.ylabel("F1 Score")

plt.ylim(0, 1)
plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_FOLDER, "f1_comparison.png")
)

plt.show()


# -----------------------------------------
# GRAPH 3: ADAPTATION ACTIONS
# -----------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results["Strategy"],
    results["Adaptation_Actions"]
)

plt.title("Number of Adaptation Actions")
plt.xlabel("Adaptation Strategy")
plt.ylabel("Number of Adaptation Actions")

plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_FOLDER, "adaptation_actions.png")
)

plt.show()


# -----------------------------------------
# GRAPH 4: EXECUTION TIME
# -----------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    results["Strategy"],
    results["Execution_Time_Seconds"]
)

plt.title("Execution Time Comparison")
plt.xlabel("Adaptation Strategy")
plt.ylabel("Execution Time (Seconds)")

plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_FOLDER, "execution_time.png")
)

plt.show()


# -----------------------------------------
# GRAPH 5: ROLLING ACCURACY
# -----------------------------------------

plt.figure(figsize=(12, 6))

window_size = 200

for strategy in monitoring["strategy"].unique():

    strategy_data = monitoring[
        monitoring["strategy"] == strategy
    ].copy()

    strategy_data = strategy_data.sort_values(
        "record"
    )

    strategy_data["correct"] = (
        strategy_data["error"] == 0
    ).astype(int)

    strategy_data["rolling_accuracy"] = (
        strategy_data["correct"]
        .rolling(
            window=window_size,
            min_periods=window_size
        )
        .mean()
    )

    plt.plot(
        strategy_data["record"],
        strategy_data["rolling_accuracy"],
        label=strategy
    )


plt.axvline(
    x=5000,
    linestyle="--",
    label="Actual Drift Point"
)

plt.title("Rolling Accuracy During Data Stream")
plt.xlabel("Record Number")
plt.ylabel("Rolling Accuracy")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_FOLDER, "rolling_accuracy.png")
)

plt.show()


# -----------------------------------------
# GRAPH 6: ERROR RATE
# -----------------------------------------

plt.figure(figsize=(12, 6))

for strategy in monitoring["strategy"].unique():

    strategy_data = monitoring[
        monitoring["strategy"] == strategy
    ].copy()

    strategy_data = strategy_data.sort_values(
        "record"
    )

    strategy_data["rolling_error"] = (
        strategy_data["error"]
        .rolling(
            window=window_size,
            min_periods=window_size
        )
        .mean()
    )

    plt.plot(
        strategy_data["record"],
        strategy_data["rolling_error"],
        label=strategy
    )


plt.axvline(
    x=5000,
    linestyle="--",
    label="Actual Drift Point"
)

plt.title("Rolling Error Rate During Data Stream")
plt.xlabel("Record Number")
plt.ylabel("Rolling Error Rate")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(FIGURE_FOLDER, "rolling_error_rate.png")
)

plt.show()


# -----------------------------------------
# FINAL SUMMARY
# -----------------------------------------

print("\n" + "=" * 60)
print("ALL PERFORMANCE GRAPHS GENERATED")
print("=" * 60)

print("\nSaved graph files:")

for filename in os.listdir(FIGURE_FOLDER):

    if filename.endswith(".png"):

        print(
            os.path.join(FIGURE_FOLDER, filename)
        )

print("\nStage 17 completed successfully!")
