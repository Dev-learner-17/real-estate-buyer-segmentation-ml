# Machine Learning Interview Handbook: Real Estate Market Intelligence

This handbook prepares engineers for ML interviews by detailing the concepts, implementations, and production considerations of the Unified Mentor Real Estate ML project.

---

## Chapter 1: Feature Engineering & Leakage Prevention

### Concept
Feature engineering transforms raw data into informational representations that ML algorithms can exploit. Data leakage occurs when a feature inadvertently contains information about the target variable that would not be available at inference time.

### Repository Implementation
The pipeline explicitly targets and removes price_per_sqft before training Model A, as it is arithmetically derived from sale_price_usd. Additionally, loor_area_sqft is log-transformed (log1p) to linearize the skewed distribution and stabilize the variance of residuals, fulfilling the Gauss-Markov assumptions for OLS. Transaction months are cyclically encoded using sine and cosine functions.

### Repository Mapping
- scripts/train.py
- src/data/validate_data.py

### Interview Explanation
"In this project, my first priority was establishing a leak-free baseline. I audited the feature space and removed price_per_sqft because it was derived directly from the target price. For continuous features like property area, I applied a log1p transformation which linearized the relationship with the target, allowing a simple Ridge Regression model to achieve an R² of 0.9399 without relying on complex ensembles."

### Common Interview Questions
- **Q**: How do you handle cyclical features like months or hours?
- **Q**: What is data leakage and how did you prevent it?

### Common Mistakes
- **Mistake**: Using ordinal encoding for months (e.g., Dec = 12, Jan = 1), implying they are far apart, rather than using sin/cos transformations.
- **Mistake**: Standard scaling before splitting data, leaking global distribution metrics into the training folds.

### Engineering Tradeoffs
- **Cyclical Encoding**: Adds dimensionality (2 features instead of 1) but correctly maps the cyclical nature of time.
- **Log Transformation**: Improves linear model fit but makes coefficient interpretation less intuitive (requires exponentiation for exact dollar impact).

### Production Considerations
In production, feature pipelines must be deterministic. Any transformation applied to the training set (like a scaler) must be saved and applied identically to the inference payload to prevent training-serving skew.

---

## Chapter 2: Property Price Forecasting (Model A)

### Concept
Regression is the prediction of a continuous target. The bias-variance tradeoff governs model selection: high-bias models (Linear Regression) underfit complex patterns but generalize stably; high-variance models (Random Forests, XGBoost) fit complex patterns but overfit noise.

### Repository Implementation
Model A targets log1p(sale_price_usd). It evaluates Ridge Regression against XGBoost, LightGBM, and Random Forest using 5-fold cross-validation. Ridge Regression emerged as the winner (R² = 0.9399, MAE = ,042).

### Repository Mapping
- scripts/train.py (Model A section)
- src/models/ (Saved artifacts)

### Interview Explanation
"I benchmarked tree ensembles against a linear baseline. Because the underlying relationship between log-area and log-price was highly linear (r ≈ 0.97), the Ridge Regression model achieved an R² of 0.9399, marginally outperforming XGBoost. I chose the linear model for production because it is parsimonious, faster to train, and avoids fitting noise, perfectly demonstrating the bias-variance tradeoff."

### Common Interview Questions
- **Q**: Why would a linear model outperform XGBoost?
- **Q**: Why did you predict the log of the price instead of the raw price?

### Common Mistakes
- **Mistake**: Automatically deploying XGBoost without checking a linear baseline.
- **Mistake**: Using R² as the sole metric without looking at MAE or RMSE to understand the absolute dollar error.

### Engineering Tradeoffs
- **Linear vs. Ensemble**: Linear models are highly interpretable and fast, but cannot capture complex interactions without explicit polynomial feature engineering.

### Production Considerations
When prices drift due to inflation or market shocks (covariate drift), a static model will systematically under-predict. Continuous monitoring of the residuals is required to trigger retraining.

---

## Chapter 3: Buyer Segmentation (K-Means)

### Concept
Unsupervised clustering partitions unlabeled data into distinct groups. K-Means minimizes the within-cluster sum of squares (WCSS).

### Repository Implementation
Buyers are segmented based on RFM (Recency, Frequency, Monetary) metrics. K-Means (k=4) was selected using the elbow method and validated against Gaussian Mixture Models and Hierarchical Clustering using the Adjusted Rand Index (ARI).

### Repository Mapping
- scripts/train.py
- src/features/

### Interview Explanation
"I implemented an RFM-based K-Means segmentation. To ensure the clusters were structurally stable and not just artifacts of the K-Means initialization, I cross-validated the assignments against Gaussian Mixture Models, achieving an ARI of > 0.57. This confirmed the presence of four distinct behavioral personas: First-Time Buyers, Corporate Buyers, Global Investors, and Luxury Investors."

### Common Interview Questions
- **Q**: How do you choose 'k' in K-Means?
- **Q**: Why must you scale data before running K-Means?

### Common Mistakes
- **Mistake**: Failing to apply StandardScaler. K-Means uses Euclidean distance, meaning features with larger magnitudes (e.g., dollars vs. age) will completely dominate the clustering.

### Engineering Tradeoffs
- **Interpretability vs. Density**: K-Means produces spherical, interpretable clusters but struggles with overlapping, non-linear boundaries compared to density-based methods like DBSCAN.

### Production Considerations
Cluster assignments must be generated offline in a batch process, as the global centroids can shift. Real-time segmentation requires training a supervised classifier (Model C) on the K-Means labels.

---

## Chapter 4: Classification Under Weak Signal (Model B)

### Concept
Binary classification separates data into two classes. When the feature space contains little predictive signal, models cannot reliably separate the classes, regardless of algorithmic complexity.

### Repository Implementation
Model B (Premium Listing Detector) predicts if a property's price-per-sqft is in the global top 25%. After evaluating Logistic Regression, XGBoost, LightGBM, and Random Forest across 80 Optuna trials, all models converged around an AUC of 0.56. Logistic Regression won (AUC = 0.5609).

### Repository Mapping
- scripts/train.py (Model B section)

### Interview Explanation
"For the Premium Listing Detector, I encountered an information ceiling. Despite rigorous hyperparameter tuning, all models converged to an AUC of ~0.56. I identified that the features had near-zero correlation with the target. Logistic regression slightly outperformed tree ensembles because it imposed a rigid linear boundary, avoiding the overfitting of noise. I tagged the model as an experimental prototype rather than inflating the results, demonstrating honest failure reporting."

### Common Interview Questions
- **Q**: What do you do if your model's AUC is 0.55?
- **Q**: Why might a simpler model generalize better on noisy data?

### Common Mistakes
- **Mistake**: Hiding poor performance or artificially inflating metrics by leaking the target into the features.
- **Mistake**: Adding more layers to a neural network when the actual problem is a lack of signal in the data.

### Engineering Tradeoffs
- **Honesty vs. Stakeholder Expectations**: Reporting a 0.56 AUC requires educating stakeholders on data limitations, but prevents catastrophic business decisions based on a random-guess model.

### Production Considerations
Models with an AUC near 0.50 should not be deployed in automated decision loops. They can be served in "Shadow Mode" to collect more data or entirely gated behind human review.

---

## Chapter 5: MLOps & Model Governance

### Concept
MLOps bridges machine learning with software engineering, focusing on CI/CD, experiment tracking, model registries, and drift monitoring.

### Repository Implementation
The pipeline utilizes MLflow for tracking parameters, metrics, and models. A custom champion-challenger promotion script ensures a new model only enters production if its CV score exceeds the current champion by a defined threshold (e.g., +0.002 R²). Evidently AI is used to monitor covariate drift.

### Repository Mapping
- src/models/registry.py
- monitoring/
- .github/workflows/

### Interview Explanation
"I built a fully automated MLOps pipeline. Training runs are logged to MLflow. During execution, a champion-challenger script evaluates the newly trained candidate against the production model. Only mathematically superior models are promoted, preventing silent degradation. I also integrated Evidently AI to track drift, enabling automated retraining triggers."

### Common Interview Questions
- **Q**: How do you prevent a worse model from silently overwriting a good one in production?
- **Q**: What is covariate drift?

### Common Mistakes
- **Mistake**: Storing models as raw .pkl files on disk without version control or lineage tracking.

### Engineering Tradeoffs
- **Automated Promotion vs. Human in the Loop**: Fully automated CI/CD retraining is fast but risky if the evaluation data is corrupted. A manual approval gate is often preferred for high-stakes models.

### Production Considerations
A mature ML platform requires separating the training environment from the inference environment. Models should be loaded via a REST API (like FastAPI) to decouple compute boundaries.
