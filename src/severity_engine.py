
class SeverityEngine:

    def __init__(self):
        self.severity_history = []

    def estimate_severity(
        self,
        hybrid_score,
        threshold,
        error_rate
    ):

        # Avoid division by zero
        if threshold is None or threshold <= 0:
            return {
                "severity_score": 0.0,
                "severity_level": "Not calibrated",
                "recommendation": "Continue monitoring"
            }

        # Calculate how far the hybrid score exceeds threshold
        excess = max(
            0.0,
            (hybrid_score - threshold) / threshold
        )

        # Combine normalized excess and prediction error rate
        severity_score = min(
            1.0,
            0.7 * excess + 0.3 * error_rate
        )

        # Classify severity
        if severity_score < 0.25:
            level = "Low"
            recommendation = "Continue monitoring"

        elif severity_score < 0.60:
            level = "Medium"
            recommendation = "Incremental model update"

        else:
            level = "High"
            recommendation = "Consider full model retraining"

        result = {
            "severity_score": round(severity_score, 4),
            "severity_level": level,
            "recommendation": recommendation
        }

        self.severity_history.append(result)

        return result


if __name__ == "__main__":

    engine = SeverityEngine()

    print("DRIFTGUARD SEVERITY ESTIMATION")
    print("--------------------------------")

    # Example test cases
    test_cases = [
        {
            "hybrid_score": 0.55,
            "threshold": 0.50,
            "error_rate": 0.10
        },
        {
            "hybrid_score": 0.80,
            "threshold": 0.50,
            "error_rate": 0.40
        },
        {
            "hybrid_score": 1.00,
            "threshold": 0.50,
            "error_rate": 0.90
        }
    ]

    for index, case in enumerate(test_cases, start=1):

        result = engine.estimate_severity(
            case["hybrid_score"],
            case["threshold"],
            case["error_rate"]
        )

        print(f"\nTest Case {index}")
        print("Severity Score:", result["severity_score"])
        print("Severity Level:", result["severity_level"])
        print("Recommendation:", result["recommendation"])

    print("\nSeverity testing completed!")
