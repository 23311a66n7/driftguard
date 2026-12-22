# DriftGuard AI – Real-World Fraud & Concept Drift Detection Platform

**DriftGuard AI** is an intelligent machine learning platform designed to detect and monitor concept drift in credit card and digital payment fraud detection systems.

Traditional fraud detection models may become less effective when transaction behaviours, payment technologies, economic conditions, or banking operations change over time. DriftGuard AI addresses this challenge through hybrid drift detection, severity assessment, and adaptive model monitoring.

## Key Features

- **Device and Payment App Changes:** Monitors changes in transaction behaviour associated with switching devices and payment applications.
- **Subscription and Free-Trial Patterns:** Analyses recurring payment behaviour and changing transaction patterns.
- **Economic and Global Events:** Studies transaction distribution changes associated with sudden economic and external events.
- **Bank Operational Changes:** Monitors changes in payment processing, authentication, and transaction system behaviour.
- **Hybrid Drift Detection:** Combines ADWIN, Page-Hinkley, and DDM algorithms.
- **Drift Severity Assessment:** Categorises detected changes based on their severity.
- **Adaptive Model Monitoring:** Supports incremental model updates and adaptation decisions.
- **Performance Evaluation:** Compares static and adaptive model performance using accuracy, precision, recall, and F1-score.
- **Visual Analytics:** Presents monitoring results, drift alerts, and model performance through an interactive dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- River
- Streamlit
- Plotly
- Matplotlib
- Machine Learning and Online Learning

## Project Objective

The main objective of DriftGuard AI is to develop a practical fraud monitoring platform capable of identifying changing transaction patterns, detecting potential model degradation, and supporting timely model adaptation.

## Project Status

Currently under development. The platform is being expanded with scenario-based monitoring, real-world-inspired transaction simulations, adaptive learning, and interactive analytics.

**Note:** Scenario-based experiments use simulated or appropriately sourced datasets. Actual bank-system monitoring requires authorised operational data.

## Future Scope

- Real-time transaction stream monitoring.
- Integration with external economic indicators.
- Advanced drift classification.
- Automated model retraining and validation.
- Explainable AI for fraud and drift alerts.
- Deployment as a scalable monitoring platform.
