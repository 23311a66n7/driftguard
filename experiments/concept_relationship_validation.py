
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load the incremental drift dataset
path = "data/raw/scenarios/seed_42/incremental_drift_dataset.csv"
df = pd.read_csv(path)

features = [
    "feature_1",
    "feature_2",
    "feature_3",
    "feature_4"
]

# Separate before-drift and after-transition data
before = df.iloc[:3000]
after = df.iloc[7000:10000]

X_before = before[features]
y_before = before["target"]

X_after = after[features]
y_after = after["target"]

def create_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

# Train on original concept
model_before = create_model()
model_before.fit(X_before, y_before)

# Train on later concept
model_after = create_model()
model_after.fit(X_after, y_after)

experiments = [
    ("Before -> Before", model_before, X_before, y_before),
    ("Before -> After", model_before, X_after, y_after),
    ("After -> After", model_after, X_after, y_after),
    ("After -> Before", model_after, X_before, y_before)
]

results = []

for name, model, X_test, y_test in experiments:

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append({
        "Experiment": name,
        "Accuracy": accuracy,
        "F1_Score": f1
    })

results_df = pd.DataFrame(results)

print("\nCONCEPT RELATIONSHIP VALIDATION")
print("=" * 60)
print(results_df.to_string(index=False))

results_df.to_csv(
    "experiments/concept_relationship_validation.csv",
    index=False
)

print("\nResults saved successfully!")
