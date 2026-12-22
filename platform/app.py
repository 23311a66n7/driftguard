
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

# --------------------------------------------------
# PROJECT PATHS AND IMPORTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "platform"))

from dataset_engine import analyze_dataset
from model_selection_engine import select_best_model
from drift_engine import run_drift_detection
from adaptation_service import run_adaptive_monitoring


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DriftGuard AI",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ DriftGuard AI")

st.caption(
    "Adaptive Machine Learning Framework "
    "for Hybrid Concept Drift Detection"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "dataset": None,
    "dataset_name": None,
    "target_column": None,
    "model_result": None,
    "model_error": None,
    "drift_result": None,
    "adaptation_result": None,
    "project_name": "",
    "project_description": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🛡️ DriftGuard Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Overview",
        "Create Project",
        "Dataset Management",
        "Automatic Model Selection",
        "Live Monitoring",
        "Drift Detection",
        "Model Adaptation",
        "Reports"
    ]
)


# --------------------------------------------------
# 1. OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "DriftGuard AI is an adaptive machine learning "
        "framework designed to monitor prediction errors, "
        "identify concept drift, evaluate drift severity "
        "and support adaptive model updates."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dataset Loaded",
        "Yes" if st.session_state.dataset is not None else "No"
    )

    col2.metric(
        "Model Trained",
        "Yes" if st.session_state.model_result is not None else "No"
    )

    col3.metric(
        "Drift Analysis",
        "Completed" if st.session_state.drift_result is not None else "Pending"
    )

    st.subheader("Main Modules")

    st.markdown("""
    - Dataset Management
    - Automatic Machine Learning Model Selection
    - Hybrid Concept Drift Detection
    - Drift Severity Assessment
    - Adaptive Model Updating
    - Performance Monitoring
    - Experiment Reports
    """)


# --------------------------------------------------
# 2. CREATE PROJECT
# --------------------------------------------------

elif page == "Create Project":

    st.header("Create New Project")

    project_name = st.text_input(
        "Project Name",
        value=st.session_state.project_name
    )

    project_description = st.text_area(
        "Project Description",
        value=st.session_state.project_description
    )

    if st.button("Save Project"):

        st.session_state.project_name = project_name
        st.session_state.project_description = project_description

        st.success("Project details saved successfully!")

    if st.session_state.project_name:

        st.subheader("Project Information")

        st.write("Project:", st.session_state.project_name)

        st.write(
            "Description:",
            st.session_state.project_description
        )


# --------------------------------------------------
# 3. DATASET MANAGEMENT
# --------------------------------------------------

elif page == "Dataset Management":

    st.header("Dataset Management")

    uploaded_file = st.file_uploader(
        "Upload CSV Dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        if (
            st.session_state.dataset_name != uploaded_file.name
            or st.session_state.dataset is None
        ):

            try:

                df = pd.read_csv(uploaded_file)

                st.session_state.dataset = df
                st.session_state.dataset_name = uploaded_file.name
                st.session_state.target_column = None
                st.session_state.model_result = None
                st.session_state.drift_result = None
                st.session_state.adaptation_result = None
                st.session_state.model_error = None

            except Exception as e:

                st.error(f"Dataset loading error: {e}")

    if st.session_state.dataset is not None:

        df = st.session_state.dataset

        st.success(
            f"Dataset loaded: {st.session_state.dataset_name}"
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.subheader("Dataset Information")

        try:

            analysis = analyze_dataset(df)

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Rows", analysis["rows"])
            c2.metric("Total Columns", analysis["columns"])
            c3.metric("Duplicate Rows", analysis["duplicates"])

            c1, c2 = st.columns(2)

            c1.write("Numerical Columns")
            c1.write(analysis["numerical_columns"])

            c2.write("Categorical Columns")
            c2.write(analysis["categorical_columns"])

            st.subheader("Column Information")

            st.dataframe(
                analysis["column_info"],
                use_container_width=True
            )

            st.subheader("Missing Values")

            st.write(analysis["missing_values"])

            st.subheader("Select Target Column")

            selected_target = st.selectbox(
                "Target column",
                df.columns.tolist(),
                index=(
                    df.columns.tolist().index(
                        st.session_state.target_column
                    )
                    if st.session_state.target_column in df.columns
                    else 0
                ),
                key="dataset_target_widget"
            )

            if st.button("Save Target Column"):

                if selected_target != st.session_state.target_column:

                    st.session_state.model_result = None
                    st.session_state.drift_result = None
                    st.session_state.adaptation_result = None

                st.session_state.target_column = selected_target

                st.success(
                    f"Target column selected: {selected_target}"
                )

        except Exception as e:

            st.error(f"Dataset analysis error: {e}")


# --------------------------------------------------
# 4. AUTOMATIC MODEL SELECTION
# --------------------------------------------------

elif page == "Automatic Model Selection":

    st.header("Automatic Model Selection")

    if st.session_state.dataset is None:

        st.warning(
            "Please upload a dataset in Dataset Management first."
        )

    else:

        df = st.session_state.dataset

        target = st.selectbox(
            "Select Target Column",
            df.columns.tolist(),
            index=(
                df.columns.tolist().index(
                    st.session_state.target_column
                )
                if st.session_state.target_column in df.columns
                else 0
            ),
            key="model_target_widget"
        )

        task = st.selectbox(
            "Select Machine Learning Task",
            ["classification", "regression"],
            key="model_task_widget"
        )

        if st.button("🚀 Train and Compare Models"):

            try:

                with st.spinner("Training and comparing models..."):

                    result = select_best_model(
                        df.copy(),
                        target,
                        task
                    )

                    st.session_state.model_result = result
                    st.session_state.target_column = target
                    st.session_state.drift_result = None
                    st.session_state.adaptation_result = None
                    st.session_state.model_error = None

            except Exception as e:

                st.session_state.model_error = str(e)
                st.session_state.model_result = None

        if st.session_state.model_error:

            st.error(st.session_state.model_error)

        if st.session_state.model_result is not None:

            result = st.session_state.model_result

            st.success("Model training completed!")

            st.subheader("Best Model")

            st.info(result["best_model_name"])

            st.subheader("Model Comparison")

            st.dataframe(
                result["comparison"],
                use_container_width=True
            )

            st.subheader("Training Information")

            c1, c2 = st.columns(2)

            c1.metric(
                "Training Records",
                result["training_records"]
            )

            c2.metric(
                "Testing Records",
                result["testing_records"]
            )


# --------------------------------------------------
# 5. LIVE MONITORING
# --------------------------------------------------

elif page == "Live Monitoring":

    st.header("Monitoring Dashboard")

    st.info(
        "This version provides offline stream-replay monitoring "
        "of the uploaded dataset. It is not connected to an "
        "external live data stream."
    )

    if st.session_state.drift_result is None:

        st.warning(
            "Run Drift Detection first to view monitoring results."
        )

    else:

        monitoring = st.session_state.drift_result["monitoring"]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Records Monitored",
            st.session_state.drift_result["total_records"]
        )

        c2.metric(
            "Drift Alerts",
            st.session_state.drift_result["drift_alerts"]
        )

        c3.metric(
            "Warnings",
            st.session_state.drift_result["warning_count"]
        )

        st.subheader("Latest Monitoring Records")

        st.dataframe(
            monitoring.tail(20),
            use_container_width=True
        )

        st.subheader("Drift Alert Distribution")

        st.bar_chart(
            monitoring["Drift Detected"].value_counts()
        )

        st.subheader("Severity Distribution")

        st.bar_chart(
            monitoring["Severity"].value_counts()
        )


# --------------------------------------------------
# 6. DRIFT DETECTION
# --------------------------------------------------

elif page == "Drift Detection":

    st.header("Hybrid Concept Drift Detection")

    st.write(
        "This module evaluates prediction errors using "
        "ADWIN, Page-Hinkley and DDM, then combines their "
        "signals using the Hybrid Drift Detector."
    )

    if st.session_state.dataset is None:

        st.warning("Please upload a dataset first.")

    elif st.session_state.model_result is None:

        st.warning(
            "Please train and select a machine learning model first."
        )

    else:

        st.info(
            f"Selected Model: "
            f"{st.session_state.model_result['best_model_name']}"
        )

        if st.button("🔍 Run Drift Detection"):

            try:

                with st.spinner("Running hybrid drift detection..."):

                    result = run_drift_detection(
                        st.session_state.dataset.copy(),
                        st.session_state.target_column,
                        st.session_state.model_result["best_model"]
                    )

                    st.session_state.drift_result = result
                    st.session_state.adaptation_result = None

            except Exception as e:

                st.error(f"Drift detection failed: {e}")

        if st.session_state.drift_result is not None:

            result = st.session_state.drift_result

            st.success("Drift detection completed!")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Records Monitored",
                result["total_records"]
            )

            c2.metric(
                "Drift Alerts",
                result["drift_alerts"]
            )

            c3.metric(
                "Warnings",
                result["warning_count"]
            )

            monitoring = result["monitoring"]

            st.subheader("Detection Results")

            st.dataframe(
                monitoring.tail(100),
                use_container_width=True
            )

            st.subheader("Hybrid Drift Score")

            fig = px.line(
                monitoring,
                x="Record",
                y=["Hybrid Score", "Threshold"],
                title="Hybrid Drift Score vs Threshold"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Prediction Error Rate")

            error_fig = px.line(
                monitoring,
                x="Record",
                y="Error Rate",
                title="Prediction Error Rate Over Records"
            )

            st.plotly_chart(
                error_fig,
                use_container_width=True
            )

            st.subheader("Drift Severity")

            alerts = monitoring[
                monitoring["Drift Detected"] == True
            ]

            st.dataframe(
                alerts[
                    [
                        "Record",
                        "Hybrid Score",
                        "Threshold",
                        "Severity",
                        "Recommendation"
                    ]
                ],
                use_container_width=True
            )

            st.subheader("Hybrid Detector Weights")

            st.write(result["final_weights"])

            st.subheader("Individual Detector Activity")

            st.write(result["detector_activity"])


# --------------------------------------------------
# 7. MODEL ADAPTATION
# --------------------------------------------------

elif page == "Model Adaptation":

    st.header("Adaptive Model Monitoring and Updating")

    st.write(
        "This module monitors prediction errors, identifies "
        "drift and applies severity-based model adaptation."
    )

    if st.session_state.dataset is None:

        st.warning("Please upload a dataset first.")

    elif st.session_state.model_result is None:

        st.warning("Please train a model first.")

    elif st.session_state.target_column is None:

        st.warning("Please select a target column first.")

    else:

        st.info(
            "Binary classification is supported by the current "
            "adaptive monitoring implementation."
        )

        if st.button("🚀 Run Adaptive Monitoring"):

            try:

                with st.spinner(
                    "Running adaptive monitoring and model updates..."
                ):

                    result = run_adaptive_monitoring(
                        st.session_state.dataset.copy(),
                        st.session_state.target_column,
                        st.session_state.model_result["best_model"]
                    )

                    st.session_state.adaptation_result = result

                st.success("Adaptive monitoring completed!")

            except Exception as e:

                st.error(
                    f"Adaptive monitoring failed: {e}"
                )

        if st.session_state.adaptation_result is not None:

            result = st.session_state.adaptation_result

            st.subheader("Adaptive Monitoring Summary")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Initial Training Records",
                result["initial_training_records"]
            )

            c2.metric(
                "Monitored Records",
                result["monitored_records"]
            )

            c3.metric(
                "Drift Alerts",
                result["drift_alerts"]
            )

            st.metric(
                "Adaptation Decision Events",
                result["adaptation_events"]
            )

            history = result["history"]

            st.subheader("Adaptation History")

            st.dataframe(
                history,
                use_container_width=True
            )

            st.subheader("Prediction Error Rate")

            fig = px.line(
                history,
                x="Record",
                y="Error Rate",
                title="Online Prediction Error Rate"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Adaptation Action Distribution")

            st.write(
                history["Adaptation Action"].value_counts()
            )

            st.subheader("Severity Distribution")

            st.write(
                history["Severity"].value_counts()
            )

            csv_data = history.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Adaptation Report",
                data=csv_data,
                file_name="driftguard_adaptation_report.csv",
                mime="text/csv"
            )

            st.caption(
                "The system uses labelled records in an offline "
                "stream simulation. Predictions are evaluated "
                "before the corresponding record is used for learning."
            )


# --------------------------------------------------
# 8. REPORTS
# --------------------------------------------------

elif page == "Reports":

    st.header("DriftGuard Reports")

    if st.session_state.model_result is not None:

        st.subheader("Model Comparison Report")

        comparison = st.session_state.model_result["comparison"]

        st.dataframe(
            comparison,
            use_container_width=True
        )

        csv_data = comparison.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Model Comparison CSV",
            data=csv_data,
            file_name="model_comparison_report.csv",
            mime="text/csv"
        )

    else:

        st.info("Train a model to generate a model comparison report.")

    if st.session_state.drift_result is not None:

        st.divider()

        st.subheader("Drift Monitoring Report")

        monitoring = st.session_state.drift_result["monitoring"]

        st.dataframe(
            monitoring,
            use_container_width=True
        )

        drift_csv = monitoring.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Drift Monitoring CSV",
            data=drift_csv,
            file_name="drift_monitoring_report.csv",
            mime="text/csv"
        )

    if st.session_state.adaptation_result is not None:

        st.divider()

        st.subheader("Adaptive Model Report")

        history = st.session_state.adaptation_result["history"]

        st.dataframe(
            history,
            use_container_width=True
        )

        adaptation_csv = history.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Adaptation Report",
            data=adaptation_csv,
            file_name="driftguard_adaptation_report.csv",
            mime="text/csv"
        )
