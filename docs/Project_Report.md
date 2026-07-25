# Parcl Real Estate ML: Machine Learning based Buyer Segmentation and Investment Profiling

## Executive Summary
This project aims to optimize real estate marketing and pricing strategies using advanced machine learning. By forecasting property prices, identifying premium listings, and segmenting buyers dynamically, we provide actionable, data-driven insights that empower executives to maximize portfolio revenue and align marketing efforts with buyer intent.

## Business Problem
Real estate transactions carry significant financial weight, but the housing market often relies on intuition rather than empirical pricing signals. 
- **Underpricing** leads to millions in lost revenue.
- **Overpricing** leads to stale listings and holding costs.
- **Generic marketing** wastes capital on unqualified leads.

Our solution implements a suite of ML models to address these inefficiencies directly, shifting the organization from a reactive posture to a proactive, AI-driven command center.

## Dataset Description
The analysis leverages two primary datasets:
1. **Properties (`properties.csv`)**: 7,305 sold and unsold listings containing structural attributes like `floor_area_sqft`, `tower_number`, `unit_category`, and temporal features.
2. **Clients (`clients.csv`)**: 2,000 unique profiles with demographic and transactional metadata.

**Data Findings & Defensibility**: Rigorous statistical testing revealed that buyer demographics are largely independent of property transaction prices. Consequently, the flagship price forecasting model relies exclusively on property attributes (e.g., area and tower location) rather than demographics, ensuring the model avoids data leakage and learns genuine market signals.

## Methodology

### 1. Clustering (Buyer Segmentation)
Buyers were segmented using **K-Means Clustering (k=4)** based on RFM (Recency, Frequency, Monetary) metrics and investment scores. 
- **Silhouette Score**: 0.149 (Optimal K=4)
- This unsupervised approach groups buyers into distinct segments (e.g., Yield-Chasing Investors, Core Families) to tailor marketing campaigns effectively.

### 2. Predictive Modeling
The machine learning pipeline involves three strictly validated models:
- **Model A (Flagship): Property Price Forecasting** 
  - **Algorithm:** Linear Regression (Baseline winner due to strong linear relationship between log-area and log-price).
  - **Target:** `log1p(sale_price_usd)`
- **Model B: Premium Listing Detector**
  - **Algorithm:** XGBoost Classifier
  - **Target:** `is_premium` (Binary flag for listings priced above the tower+category median).
  - **Note:** Tagged as *Experimental* due to near-random discrimination boundaries (AUC ≈ 0.50). Retained for interpretability and transparency.
- **Model C: Buyer Segment Classifier**
  - **Algorithm:** XGBoost Classifier
  - **Target:** `cluster_km` (Predicts the assigned cluster segment from registration-time features).

### 3. MLOps & Production Engineering
- **Data Validation**: Strict Pydantic-style validation (`validate_data.py`) acts as a gatekeeper, rejecting schema violations before training runs.
- **Champion-Challenger Promotion**: Models are tracked in **MLflow Registry**. A new model candidate only replaces the current Production model if it mathematically beats the existing metric threshold (e.g., `candidate_r2 > prod_r2 + 0.002`).
- **Drift Monitoring**: Integration with **Evidently AI** tracks feature distribution changes and triggers automated retraining when statistically significant drift occurs.

## Final Metrics
| Model | Goal | Primary Metric | Result | Status |
|---|---|---|---|---|
| **Model A** | Price Forecast | R² (5-fold CV) | **0.9399** | ✅ Production |
| **Model C** | Segment Classifier | Weighted F1 | **0.658** | ✅ Production |
| **Model B** | Premium Detector | AUC | **0.500** | ⚠ Experimental |

## Dashboard Architecture
The outputs of the MLflow models, alongside SHAP feature importance analysis, are seamlessly integrated into a multipage **Streamlit Dashboard** providing an Executive Command Center, AI Strategy insights, and Model Health Monitoring.
