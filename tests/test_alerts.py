import pytest
from src.utils.alerts import (
    evaluate_metric,
    generate_executive_alerts,
    compute_portfolio_risk_index,
)
import pandas as pd


def test_evaluate_metric():
    # Test inverse metrics (lower is better)
    assert evaluate_metric(0.15, 0.1, 0.2, inverse=True) == "HIGH"
    assert evaluate_metric(0.25, 0.1, 0.2, inverse=True) == "CRITICAL"
    assert evaluate_metric(0.05, 0.1, 0.2, inverse=True) == "OK"

    # Test standard metrics (higher is better)
    assert evaluate_metric(0.70, 0.75, 0.65, inverse=False) == "HIGH"
    assert evaluate_metric(0.60, 0.75, 0.65, inverse=False) == "CRITICAL"
    assert evaluate_metric(0.80, 0.75, 0.65, inverse=False) == "OK"


def test_generate_executive_alerts(mock_df, mock_kpis, mock_model_metrics, mock_cluster_metrics):
    alerts = generate_executive_alerts(mock_df, mock_kpis, mock_model_metrics, mock_cluster_metrics)
    assert isinstance(alerts, list)
    # Since silhouette in mock is 0.65, there should be no clustering alert.
    # We can test the structure
    for alert in alerts:
        assert "severity" in alert
        assert "message" in alert


def test_compute_portfolio_risk_index():
    alerts = [
        {"severity": "CRITICAL"},
        {"severity": "HIGH"},
        {"severity": "MEDIUM"},
        {"severity": "LOW"},
    ]
    risk_index = compute_portfolio_risk_index(alerts)
    # 3 + 2 + 1 + 0 = 6, but max is 10
    assert risk_index == 6.0
