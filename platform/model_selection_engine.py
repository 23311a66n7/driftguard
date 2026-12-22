
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def select_best_model(df, target_column, task):

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    if target_column not in df.columns:
        raise ValueError("Target column does not exist.")

    # Normalize task selection
    task = str(task).strip().lower()

    if task in ["classification", "classifier", "classification task"]:
        task = "classification"

    elif task in ["regression", "regressor", "regression task"]:
        task = "regression"

    else:
        raise ValueError(
            f"Unsupported machine learning task: {task}"
        )

    # Separate features and target
    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].copy()

    # Remove rows with missing target values
    valid_rows = y.notna()

    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    if X.empty:
        raise ValueError("No usable records found.")

    if X.shape[1] == 0:
        raise ValueError("Dataset has no input features.")

    # Identify numerical and categorical features
    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if len(numerical_columns) + len(categorical_columns) != X.shape[1]:
        raise ValueError(
            "Unsupported feature type found. "
            "Please check your dataset columns."
        )

    # Preprocessing
    transformers = []

    if numerical_columns:

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numerical_columns)
        )

    if categorical_columns:

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    # Select candidate models
    if task == "classification":

        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        }

    else:

        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError(
                "Regression requires a numerical target column."
            )

        models = {
            "Linear Regression": LinearRegression(),

            "Decision Tree Regressor": DecisionTreeRegressor(
                random_state=42
            ),

            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )
        }

    # Train-test split
    stratify = None

    if task == "classification":

        if y.value_counts().min() >= 2:
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=stratify
    )

    results = []
    trained_models = {}

    # Train and evaluate
    for model_name, estimator in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        trained_models[model_name] = pipeline

        if task == "classification":

            accuracy = accuracy_score(y_test, predictions)

            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )

            results.append({
                "Model": model_name,
                "Accuracy": round(accuracy, 4),
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1 Score": round(f1, 4)
            })

        else:

            mae = mean_absolute_error(y_test, predictions)

            rmse = np.sqrt(
                mean_squared_error(y_test, predictions)
            )

            r2 = r2_score(y_test, predictions)

            results.append({
                "Model": model_name,
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "R2 Score": round(r2, 4)
            })

    comparison = pd.DataFrame(results)

    # Select best model
    if task == "classification":

        comparison = comparison.sort_values(
            by="F1 Score",
            ascending=False
        )

    else:

        comparison = comparison.sort_values(
            by="RMSE",
            ascending=True
        )

    comparison = comparison.reset_index(drop=True)

    best_model_name = comparison.iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    return {
        "best_model_name": best_model_name,
        "best_model": best_model,
        "comparison": comparison,
        "task": task,
        "training_records": len(X_train),
        "testing_records": len(X_test)
    }
