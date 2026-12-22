
import os
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

EXPERIMENT_FOLDER = os.path.join(
    PROJECT_ROOT,
    "experiments"
)

FIGURE_FOLDER = os.path.join(
    EXPERIMENT_FOLDER,
    "scenario_figures"
)

os.makedirs(FIGURE_FOLDER, exist_ok=True)


# ==========================================
# LOAD EXPERIMENT RESULTS
# ==========================================

results_path = os.path.join(
    EXPERIMENT_FOLDER,
    "scenario_comparison_results.csv"
)

monitoring_path = os.path.join(
    EXPERIMENT_FOLDER,
    "scenario_comparison_monitoring.csv"
)

results = pd.read_csv(results_path)
monitoring = pd.read_csv(monitoring_path)

print("=" * 60)
print("DRIFTGUARD SCENARIO VISUALIZATION")
print("=" * 60)


# ==========================================
# GRAPH 1: DETECTOR ALERT COMPARISON
# ==========================================

alert_data = results.pivot(
    index="Scenario",
    columns="Detector",
    values="Total_Alert_Events"
)

alert_data.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Detector Alert Comparison Across Scenarios")
plt.xlabel("Drift Scenario")
plt.ylabel("Number of Alert Events")

plt.xticks(rotation=15)
plt.legend(title="Detector")
plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_FOLDER,
        "detector_alert_comparison.png"
    )
)

plt.show()


# ==========================================
# GRAPH 2: DETECTION DELAY
# ==========================================

delay_data = results.dropna(
    subset=["Detection_Delay_From_First_Transition"]
)

delay_pivot = delay_data.pivot(
    index="Scenario",
    columns="Detector",
    values="Detection_Delay_From_First_Transition"
)

delay_pivot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Detection Delay Across Drift Scenarios")
plt.xlabel("Drift Scenario")
plt.ylabel("Records Until First Detection")

plt.xticks(rotation=15)
plt.legend(title="Detector")
plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_FOLDER,
        "detection_delay_comparison.png"
    )
)

plt.show()


# ==========================================
# GRAPH 3: ACCURACY COMPARISON
# ==========================================

accuracy_data = results.drop_duplicates(
    subset=["Scenario"]
)

plt.figure(figsize=(10, 6))

plt.bar(
    accuracy_data["Scenario"],
    accuracy_data["Accuracy"]
)

plt.title("Model Accuracy Across Drift Scenarios")
plt.xlabel("Drift Scenario")
plt.ylabel("Accuracy")

plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_FOLDER,
        "scenario_accuracy.png"
    )
)

plt.show()


# ==========================================
# GRAPH 4: ROLLING ERROR RATE
# ==========================================

plt.figure(figsize=(13, 7))

window_size = 200

for scenario in monitoring["scenario"].unique():

    scenario_data = monitoring[
        monitoring["scenario"] == scenario
    ].copy()

    scenario_data = scenario_data.sort_values(
        "record"
    )

    scenario_data["rolling_error"] = (
        scenario_data["error"]
        .rolling(
            window=window_size,
            min_periods=window_size
        )
        .mean()
    )

    plt.plot(
        scenario_data["record"],
        scenario_data["rolling_error"],
        label=scenario
    )


# Transition reference lines
transition_points = {
    "sudden_drift": [5000],
    "gradual_drift": [4000, 6000],
    "incremental_drift": [3000, 7000],
    "recurring_drift": [2500, 5000, 7500]
}

for scenario, points in transition_points.items():

    for point in points:

        plt.axvline(
            x=point,
            linestyle="--",
            alpha=0.35
        )


plt.title("Rolling Error Rate Across Drift Scenarios")
plt.xlabel("Record Number")
plt.ylabel("Rolling Error Rate")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        FIGURE_FOLDER,
        "scenario_rolling_error.png"
    )
)

plt.show()


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("SCENARIO VISUALIZATION COMPLETED")
print("=" * 60)

print("\nGenerated graphs:")

for filename in os.listdir(FIGURE_FOLDER):

    if filename.endswith(".png"):
        print(filename)

print("\nSaved in:")
print(FIGURE_FOLDER)

print("\nStage 18 Step 3 completed successfully!")
