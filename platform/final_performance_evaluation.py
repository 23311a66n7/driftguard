
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Project paths
ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = ROOT / "experiments"
EXPERIMENTS.mkdir(exist_ok=True)

# Reproducible experiment
np.random.seed(42)

print("=" * 65)
print("DRIFTGUARD FINAL PERFORMANCE EVALUATION")
print("=" * 65)

# --------------------------------------------------
# 1. Generate controlled dataset with concept drift
# --------------------------------------------------

total_records = 6000
drift_point = 3000

X = np.random.normal(0, 1, (total_records, 5))

y = np.zeros(total_records, dtype=int)

# Before drift: positive relationship
y[:drift_point] = (
    X[:drift_point, 0] + X[:drift_point, 1] > 0
).astype(int)

# After drift: relationship reverses
y[drift_point:] = (
    X[drift_point:, 0] + X[drift_point:, 1] < 0
).astype(int)

df = pd.DataFrame(
    X,
    columns=[f"feature_{i}" for i in range(1, 6)]
)
df["target"] = y

print("\nDataset records:", total_records)
print("Concept drift point:", drift_point)

# --------------------------------------------------
# 2. Split data chronologically
# --------------------------------------------------

initial_end = 2400
adaptation_end = 4200

initial_data = df.iloc[:initial_end]
adaptation_data = df.iloc[initial_end:adaptation_end]
test_data = df.iloc[adaptation_end:]

feature_columns = [f"feature_{i}" for i in range(1, 6)]

X_initial = initial_data[feature_columns]
y_initial = initial_data["target"]

X_adaptation = adaptation_data[feature_columns]
y_adaptation = adaptation_data["target"]

X_test = test_data[feature_columns]
y_test = test_data["target"]

# --------------------------------------------------
# 3. Train static model
# --------------------------------------------------

static_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SGDClassifier(
        loss="log_loss",
        random_state=42
    ))
])

static_model.fit(X_initial, y_initial)

static_predictions = static_model.predict(X_test)

# --------------------------------------------------
# 4. Train adaptive model
# --------------------------------------------------

adaptive_model = clone(static_model)
adaptive_model.fit(X_initial, y_initial)

# Update using the adaptation period
adaptive_model.named_steps["scaler"].partial_fit(X_adaptation)

# Transform adaptation data using updated scaler
adaptation_scaled = adaptive_model.named_steps[
    "scaler"
].transform(X_adaptation)

# Refit classifier on adaptation data
adaptive_model.named_steps["classifier"].fit(
    adaptation_scaled,
    y_adaptation
)

adaptive_predictions = adaptive_model.predict(X_test)

# --------------------------------------------------
# 5. Calculate performance metrics
# --------------------------------------------------

def calculate_metrics(actual, predicted):
    return {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1 Score": f1_score(
            actual, predicted, zero_division=0
        )
    }


static_metrics = calculate_metrics(
    y_test, static_predictions
)

adaptive_metrics = calculate_metrics(
    y_test, adaptive_predictions
)

# --------------------------------------------------
# 6. Display comparison
# --------------------------------------------------

comparison = pd.DataFrame({
    "Static Model": static_metrics,
    "Adaptive Model": adaptive_metrics
})

print("\nFINAL MODEL PERFORMANCE COMPARISON")
print("=" * 65)
print(comparison.round(4))

# --------------------------------------------------
# 7. Calculate improvement
# --------------------------------------------------

improvement = pd.DataFrame({
    "Metric": list(static_metrics.keys()),
    "Static Model": list(static_metrics.values()),
    "Adaptive Model": list(adaptive_metrics.values())
})

improvement["Improvement"] = (
    improvement["Adaptive Model"]
    - improvement["Static Model"]
)

print("\nPERFORMANCE IMPROVEMENT")
print("=" * 65)
print(improvement.round(4).to_string(index=False))

# --------------------------------------------------
# 8. Save reports
# --------------------------------------------------

comparison_path = (
    EXPERIMENTS / "final_performance_comparison.csv"
)

improvement_path = (
    EXPERIMENTS / "final_performance_improvement.csv"
)

comparison.to_csv(comparison_path)
improvement.to_csv(improvement_path, index=False)

print("\nREPORT SAVING COMPLETED")
print("Comparison:", comparison_path)
print("Improvement:", improvement_path)

print("\nFINAL PERFORMANCE EVALUATION COMPLETED")
