# Real Estate Market Intelligence Ecosystem

An applied machine learning project for real estate property price forecasting and buyer segmentation. This repository demonstrates a complete, deployable MLOps pipeline including data validation, experiment tracking, model registry governance, and interactive dashboarding.

## Project Overview
This system is designed to systematize real estate pricing and buyer engagement strategies. It implements three models:
- **Model A**: Property Price Forecasting (Ridge Regression)
- **Model B**: Premium Listing Detector (Logistic Regression - Prototype)
- **Model C**: Buyer Segment Classifier (LightGBM)

## System Architecture
The repository implements a strict, linear pipeline ensuring separation of concerns:
Training Pipeline -> Validation -> Feature Engineering -> Training -> Evaluation -> Artifact Generation -> Registry -> Inference -> Dashboard -> Monitoring -> Retraining

## Repository Layout
`	ext
├── dashboard/          # Streamlit UI and presentation layer
├── src/                # Reusable modules (data, features, models, serving)
├── scripts/            # Executable pipelines (train.py)
├── models/             # MLflow registry and generated artifacts
├── data/               # Raw and processed datasets
├── configs/            # Global configuration and paths
├── reports/            # Generated papers, knowledge books, and audits
├── requirements/       # Modular dependency files
├── Makefile            # Build and execution automation
└── README.md
`

## Installation
`ash
git clone <repository_url>
cd Unified_mentor_project_3_finance
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
make install
`

## Quick Start
To run the entire pipeline end-to-end:
`ash
make train
make dashboard
`

## Pipeline Execution
The training pipeline (scripts/train.py) executes schema validation, feature engineering, and hyperparameter tuning. All parameters, metrics, and models are tracked in an SQLite-backed MLflow instance (mlruns/). A champion-challenger script evaluates new models against the production registry before promotion.

## Generated Artifacts
Execution generates several artifacts in the models/ directory:
- Serialized model .pkl files
- SHAP value CSVs (Global, Local, Dependence)
- Calibration curves and prediction samples
- MODEL_CARD.md detailing ethical considerations and feature use.

## Dashboard
The dashboard/app.py script launches a multi-page Streamlit application serving pre-computed artifacts, providing visualizations for clustering (PCA/UMAP), geographic distributions, and SHAP explainability.

## Reproducibility
- **Python Version**: 3.10
- **Operating System**: Windows / Linux
- **Dependency Management**: pip
- **Random Seed**: 42 enforced across all estimators and splits.
- **Hardware Assumptions**: Standard consumer CPU (execution < 5 minutes).

## Metrics Summary
- **Model A (Ridge Regression)**: R² = 0.9399, MAE = ,042
- **Model B (Logistic Regression)**: AUC = 0.5609
- **Model C (LightGBM)**: Holdout Weighted F1 = 0.6409, Accuracy = 67.67%

## Limitations
The dataset exhibits simplified relationships characteristic of educational environments. The performance of Model B represents an observed information ceiling given the weak correlation between available features and the premium listing target. Model C's accuracy is strictly bounded by the underlying ambiguity of the unsupervised K-Means clusters.

## Future Work
Future iterations will focus on:
- Integrating external macroeconomic indicators to improve Model B.
- Migrating the local MLflow registry to a managed cloud provider.
- Deploying the inference API using Docker and Kubernetes.
