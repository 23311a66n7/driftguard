
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from drift_detectors import DriftDetectors
from hybrid_detector import HybridDriftDetector


# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

RANDOM_SEED = 42
RECORDS_PER_SCENARIO = 2000
NORMAL_ERROR = 0.02
HIGH_ERROR = 0.30


# --------------------------------------------------
# GENERATE DRIFT SCENARIOS
# --------------------------------------------------

def generate_sudden_drift(rng):

    normal = rng.binomial(
        1, NORMAL_ERROR, 1000
    )

    drift = rng.binomial(
        1, HIGH_ERROR, 1000
    )

    return np.concatenate([normal, drift])


def generate_gradual_drift(rng):

    probabilities = np.concatenate([
        np.full(500, NORMAL_ERROR),
        np.linspace(NORMAL_ERROR, HIGH_ERROR, 500),
        np.full(1000, HIGH_ERROR)
    ])

    return rng.binomial(1, probabilities)


def generate_recurring_drift(rng):

    probabilities = np.concatenate([
        np.full(500, NORMAL_ERROR),
        np.full(500, HIGH_ERROR),
        np.full(500, NORMAL_ERROR),
        np.full(500, HIGH_ERROR)
    ])

    return rng.binomial(1, probabilities)


# --------------------------------------------------
# RUN ONE SCENARIO
# --------------------------------------------------

def evaluate_scenario(name, errors):

    detectors = DriftDetectors()

    hybrid = HybridDriftDetector(
        calibration_size=100
    )

    records = []

    for index, error in enumerate(errors):

        signals = detectors.update(int(error))

        result = hybrid.update(signals)

        records.append({
            "Scenario": name,
            "Record": index + 1,
            "Prediction_Error": int(error),
            "ADWIN": signals["ADWIN"],
            "Page_Hinkley": signals["Page_Hinkley"],
            "DDM": signals["DDM"],
            "Hybrid_Score": result["hybrid_score"],
            "Threshold": result["threshold"],
            "Drift_Detected": result["drift_detected"],
            "Warning": result["warning_detected"]
        })

    df = pd.DataFrame(records)

    alert_records = df[
        df["Drift_Detected"] == True
    ]["Record"].tolist()

    return {
        "name": name,
        "data": df,
        "total_alerts": len(alert_records),
        "alert_records": alert_records,
        "weights": hybrid.weights.copy(),
        "activity": hybrid.detector_activity.copy()
    }


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    print("\nDRIFTGUARD MULTI-SCENARIO VALIDATION")
    print("=" * 60)

    rng = np.random.default_rng(RANDOM_SEED)

    scenarios = {
        "Sudden Drift": generate_sudden_drift(rng),
        "Gradual Drift": generate_gradual_drift(rng),
        "Recurring Drift": generate_recurring_drift(rng)
    }

    all_results = []
    summary = []

    for name, errors in scenarios.items():

        print("\nRunning:", name)

        result = evaluate_scenario(name, errors)

        all_results.append(result["data"])

        summary.append({
            "Scenario": name,
            "Records": len(errors),
            "Drift Alerts": result["total_alerts"],
            "Detector Activity": str(result["activity"]),
            "Final Weights": str(result["weights"])
        })

        print("Total alerts:", result["total_alerts"])
        print("Alert records:", result["alert_records"])
        print("Detector activity:", result["activity"])

    # Combine scenario results
    combined = pd.concat(
        all_results,
        ignore_index=True
    )

    summary_df = pd.DataFrame(summary)

    # Save results
    output_dir = BASE_DIR / "experiments"
    output_dir.mkdir(exist_ok=True)

    combined.to_csv(
        output_dir / "multi_scenario_details.csv",
        index=False
    )

    summary_df.to_csv(
        output_dir / "multi_scenario_summary.csv",
        index=False
    )

    print("\nFINAL SCENARIO COMPARISON")
    print("=" * 60)

    print(summary_df.to_string(index=False))

    print("\nFiles saved:")
    print(output_dir / "multi_scenario_details.csv")
    print(output_dir / "multi_scenario_summary.csv")

    print("\nMULTI-SCENARIO VALIDATION FINISHED")


if __name__ == "__main__":
    main()
