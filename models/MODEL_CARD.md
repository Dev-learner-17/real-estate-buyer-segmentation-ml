# Model Card: Parcl Real Estate ML Models

## Objective
Provide robust predictive and prescriptive analytics for real estate buyer segmentation and property price evaluation.

## Data
- **Training Data:** `data/raw/properties.csv`, `data/raw/clients.csv`
- **Features Used:** Demographic data, transaction history, property characteristics, geographical data.
- **Preprocessing:** Outlier removal, standard scaling for continuous variables, one-hot encoding for categorical variables.

## Models
1. **Property Price Predictor (Model A)**
   - **Type:** XGBoost Regressor
   - **Metrics:** MAE, RMSE, R-squared
2. **Premium Detector (Model B)**
   - **Type:** RandomForest Classifier
   - **Metrics:** F1 Score, Precision, Recall
3. **Buyer Segmentation (Model C)**
   - **Type:** K-Means Clustering / Gradient Boosting Classifier
   - **Metrics:** Silhouette Score, Accuracy

## Limitations
- Models are trained on historical data up to [Date] and may not reflect recent market shocks.
- Geographic constraints: Model is optimized for the specific regions in the training data.

## Ethical Considerations
- Ensure no discriminatory features (e.g., race, religion) are used in buyer segmentation.
- Continual drift monitoring is recommended to ensure fair predictions across demographics.
