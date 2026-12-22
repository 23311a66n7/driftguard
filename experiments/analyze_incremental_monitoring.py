
import os
import pandas as pd

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

filepath = os.path.join(
    PROJECT_ROOT,
    "experiments",
    "incremental_detection_monitoring.csv"
)

data = pd.read_csv(filepath)

DRIFT_ONSET = 3000

print("=" * 65)
print("DRIFTGUARD INCREMENTAL DETECTOR DIAGNOSTIC")
print("=" * 65)

for seed, group in data.groupby("Seed"):

    group = group.sort_values("Record")

    baseline = group["Baseline_Error_Rate"].dropna()
    thresholds = group["Adaptive_Threshold"].dropna()

    recent = group["Recent_Error_Rate"].dropna()

    before = group[group["Record"] < DRIFT_ONSET]
    after = group[group["Record"] >= DRIFT_ONSET]

    false_alerts = int(
        before["Incremental_Alert"].sum()
    )

    post_alerts = int(
        after["Incremental_Alert"].sum()
    )

    print(f"\nSEED: {seed}")
    print("-" * 45)

    print(
        "Baseline error rate:",
        round(float(baseline.iloc[0]), 4)
        if len(baseline) else "Not available"
    )

    print(
        "Detection threshold:",
        round(float(thresholds.iloc[0]), 4)
        if len(thresholds) else "Not available"
    )

    print(
        "Average recent error rate:",
        round(float(recent.mean()), 4)
        if len(recent) else "Not available"
    )

    print(
        "Maximum recent error rate:",
        round(float(recent.max()), 4)
        if len(recent) else "Not available"
    )

    print("False alarms:", false_alerts)
    print("Post-onset alert events:", post_alerts)

print("\n" + "=" * 65)
print("DIAGNOSTIC COMPLETED")
print("=" * 65)
