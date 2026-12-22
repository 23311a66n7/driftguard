
import sys
import os

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from src.hybrid_detector import HybridDriftDetector

print("=" * 55)
print("DRIFTGUARD HYBRID DETECTOR TEST")
print("=" * 55)

detector = HybridDriftDetector()

# Test 1: Calibrate using normal, no-drift signals
print("\nTEST 1: Threshold Calibration")

normal_signals = {
    "ADWIN": False,
    "Page_Hinkley": False,
    "DDM": False
}

for i in range(100):
    result = detector.update(normal_signals)

print("Calibration completed:", result["calibrated"])
print("Calibrated threshold:", result["threshold"])

# Test 2: Send a drift signal from ADWIN
print("\nTEST 2: Drift Detection")

drift_signals = {
    "ADWIN": True,
    "Page_Hinkley": False,
    "DDM": False
}

result = detector.update(drift_signals)

print("Hybrid score:", result["hybrid_score"])
print("Drift detected:", result["drift_detected"])
print("Alert reason:", result["alert_reason"])

# Test 3: Check detector weights
print("\nTEST 3: Weight Validation")

print("Updated weights:", result["weights"])

weight_sum = sum(result["weights"].values())

print("Sum of weights:", round(weight_sum, 6))

if abs(weight_sum - 1.0) <= 0.0002:
    print("Weight validation: PASSED")
    print("Reason: Small difference due to decimal rounding.")
else:
    print("Weight validation: FAILED")
print("\n" + "=" * 55)
print("HYBRID DETECTOR TEST COMPLETED")
print("=" * 55)
