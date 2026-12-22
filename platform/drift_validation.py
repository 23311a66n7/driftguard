
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from drift_detectors import DriftDetectors
from hybrid_detector import HybridDriftDetector


def run_validation():

    print("\nDRIFTGUARD CONTROLLED DRIFT VALIDATION")
    print("=" * 55)

    # Reproducible experiment
    rng = np.random.default_rng(42)

    normal_records = 1000
    drift_records = 1000

    # Normal phase: low prediction error
    normal_errors = rng.binomial(
        1, 0.02, normal_records
    )

    # Drift phase: deliberately increased prediction error
    drift_errors = rng.binomial(
        1, 0.30, drift_records
    )

    error_stream = np.concatenate([
        normal_errors,
        drift_errors
    ])

    detectors = DriftDetectors()

    hybrid = HybridDriftDetector(
        calibration_size=100
    )

    records = []

    for index, error in enumerate(error_stream):

        phase = (
            "Normal"
            if index < normal_records
            else "Drift"
        )

        signals = detectors.update(int(error))

        result = hybrid.update(signals)

        records.append({
            "Record": index + 1,
            "Phase": phase,
            "Prediction_Error": int(error),
            "ADWIN": signals["ADWIN"],
            "Page_Hinkley": signals["Page_Hinkley"],
            "DDM": signals["DDM"],
            "Hybrid_Score": result["hybrid_score"],
            "Threshold": result["threshold"],
            "Drift_Detected": result["drift_detected"],
            "Warning": result["warning_detected"]
        })

    results = pd.DataFrame(records)

    # Separate normal and drift phases
    normal_phase = results[
        results["Phase"] == "Normal"
    ]

    drift_phase = results[
        results["Phase"] == "Drift"
    ]

    normal_alerts = int(
        normal_phase["Drift_Detected"].sum()
    )

    drift_alerts = int(
        drift_phase["Drift_Detected"].sum()
    )

    first_drift_alert = drift_phase[
        drift_phase["Drift_Detected"]
    ]

    print("\nEXPERIMENT CONFIGURATION")
    print("-" * 40)
    print("Normal records:", normal_records)
    print("Drift records:", drift_records)
    print("Normal error probability: 0.02")
    print("Drift error probability: 0.30")

    print("\nVALIDATION RESULTS")
    print("-" * 40)
    print("Normal phase alerts:", normal_alerts)
    print("Drift phase alerts:", drift_alerts)

    if not first_drift_alert.empty:

        first_record = int(
            first_drift_alert.iloc[0]["Record"]
        )

        print(
            "First drift alert record:",
            first_record
        )

        print(
            "Detection delay:",
            first_record - normal_records,
            "records"
        )

    else:

        print("No drift alert generated in drift phase.")

    print("\nDETECTOR ACTIVITY")
    print("-" * 40)

    for detector, count in hybrid.detector_activity.items():
        print(detector, ":", count)

    print("\nFINAL HYBRID WEIGHTS")
    print("-" * 40)

    for detector, weight in hybrid.weights.items():
        print(detector, ":", round(weight, 4))

    # Save experiment results
    output_dir = BASE_DIR / "experiments"
    output_dir.mkdir(exist_ok=True)

    output_file = (
        output_dir / "controlled_drift_validation.csv"
    )

    results.to_csv(output_file, index=False)

    print("\nComplete results saved to:")
    print(output_file)

    print("\nVALIDATION FINISHED")


if __name__ == "__main__":
    run_validation()
