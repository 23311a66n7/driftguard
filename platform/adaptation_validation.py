
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "platform"))

from model_selection_engine import select_best_model
from adaptation_service import run_adaptive_monitoring


def main():

    print("=" * 60)
    print("DRIFTGUARD ADAPTATION VALIDATION")
    print("=" * 60)

    # ------------------------------------------
    # 1. CREATE CONTROLLED DATASET
    # ------------------------------------------

    np.random.seed(42)

    total_records = 5000
    drift_point = 3000

    X = np.random.normal(
        0,
        1,
        size=(total_records, 5)
    )

    df = pd.DataFrame(
        X,
        columns=[
            "feature_1",
            "feature_2",
            "feature_3",
            "feature_4",
            "feature_5"
        ]
    )

    # Original concept
    before_drift = (
        df["feature_1"] + df["feature_2"] > 0
    ).astype(int)

    # Changed concept
    after_drift = (
        df["feature_1"] + df["feature_2"] < 0
    ).astype(int)

    df["target"] = before_drift

    # Introduce sudden concept drift
    df.loc[drift_point:, "target"] = (
        after_drift.iloc[drift_point:].values
    )

    print("\nDataset Information")
    print("Total records:", total_records)
    print("Records before drift:", drift_point)
    print("Records after drift:", total_records - drift_point)

    print(
        "\nConcept relationship changed after record:",
        drift_point
    )

    # ------------------------------------------
    # 2. PREPARE MODEL
    # ------------------------------------------

    print("\nPreparing preprocessing pipeline...")

    model_result = select_best_model(
        df.copy(),
        "target",
        "classification"
    )

    pipeline = model_result["best_model"]

    print("Preprocessing pipeline prepared.")

    # ------------------------------------------
    # 3. RUN ADAPTIVE MONITORING
    # ------------------------------------------

    print("\nRunning adaptive monitoring...")

    result = run_adaptive_monitoring(
        df.copy(),
        "target",
        pipeline
    )

    # ------------------------------------------
    # 4. EXTRACT RESULTS
    # ------------------------------------------

    history = result["history"]

    print("\n" + "=" * 60)
    print("ADAPTATION VALIDATION RESULTS")
    print("=" * 60)

    print(
        "Initial training records:",
        result["initial_training_records"]
    )

    print(
        "Monitored records:",
        result["monitored_records"]
    )

    print(
        "Drift alerts:",
        result["drift_alerts"]
    )

    print(
        "Adaptation decision events:",
        result["adaptation_events"]
    )

    print("\nAdaptation Action Distribution:")

    print(
        history["Adaptation Action"].value_counts()
    )

    print("\nSeverity Distribution:")

    print(
        history["Severity"].value_counts()
    )

    print("\nFirst 10 Drift Alerts:")

    alerts = history[
        history["Drift Detected"] == True
    ]

    if alerts.empty:

        print("No drift alerts detected.")

    else:

        print(
            alerts[
                [
                    "Record",
                    "Error Rate",
                    "Severity",
                    "Adaptation Action"
                ]
            ].head(10).to_string(index=False)
        )

    # ------------------------------------------
    # 5. SAVE VALIDATION REPORT
    # ------------------------------------------

    output_dir = BASE_DIR / "experiments"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir / "adaptation_validation.csv"
    )

    history.to_csv(
        output_file,
        index=False
    )

    # Save a separate summary report
    summary = pd.DataFrame([{
        "Total Records": total_records,
        "Initial Training Records": result[
            "initial_training_records"
        ],
        "Monitored Records": result[
            "monitored_records"
        ],
        "Drift Alerts": result[
            "drift_alerts"
        ],
        "Adaptation Events": result[
            "adaptation_events"
        ]
    }])

    summary_file = (
        output_dir / "adaptation_validation_summary.csv"
    )

    summary.to_csv(
        summary_file,
        index=False
    )

    # ------------------------------------------
    # 6. FINAL CONFIRMATION
    # ------------------------------------------

    print("\n" + "=" * 60)
    print("REPORT SAVING COMPLETED")
    print("=" * 60)

    print("\nMonitoring report:")
    print(output_file.resolve())

    print("\nSummary report:")
    print(summary_file.resolve())

    print("\nMonitoring report exists:", output_file.exists())
    print("Summary report exists:", summary_file.exists())

    print("\nVALIDATION COMPLETED")


if __name__ == "__main__":
    main()
