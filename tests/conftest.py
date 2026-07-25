import pytest
import pandas as pd
import numpy as np

@pytest.fixture
def mock_kpis():
    return {
        "total_revenue": 1000000.0,
        "total_customers": 500,
        "avg_sale_price": 2000.0,
        "investment_rate": 0.45,
        "loan_rate": 0.60
    }

@pytest.fixture
def mock_df():
    return pd.DataFrame({
        "country": ["USA", "USA", "UK", "UK", "Germany"],
        "loan_flag": [1, 0, 1, 1, 0],
        "investment_tier": ["Gold", "Silver", "Platinum", "Bronze", "Gold"],
        "avg_price": [2000, 3000, 4000, 1000, 2500],
        "intent_proba_cal": [0.8, 0.2, 0.9, 0.4, 0.6],
        "investment_flag": [1, 0, 1, 0, 1]
    })

@pytest.fixture
def mock_model_metrics():
    return {
        "AUC": 0.85,
        "AUC_OOT": 0.82,
        "PR_AUC": 0.75,
        "Brier_Score": 0.12
    }

@pytest.fixture
def mock_cluster_metrics():
    return {
        "silhouette": 0.65,
        "optimal_k": 4
    }
