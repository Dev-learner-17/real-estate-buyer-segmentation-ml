import pytest
import numpy as np
from src.utils.metrics import (
    compute_psi,
    psi_status,
    compute_auc_trapezoid,
    compute_roc_curve,
    compute_pr_curve,
    compute_calibration_curve,
)


def test_compute_psi():
    # Identical distributions should have ~0 PSI
    ref = np.random.normal(0, 1, 1000)
    cur = np.copy(ref)
    psi = compute_psi(ref, cur, buckets=10)
    assert psi < 0.01

    # Shifted distributions should have higher PSI
    cur_shifted = np.random.normal(1, 1, 1000)
    psi_shifted = compute_psi(ref, cur_shifted, buckets=10)
    assert psi_shifted > 0.1


def test_psi_status():
    assert psi_status(0.05)[0] == "Stable"
    assert psi_status(0.15)[0] == "Slight Drift"
    assert psi_status(0.25)[0] == "Significant"


def test_compute_auc_trapezoid():
    x = np.array([0, 0.5, 1])
    y = np.array([0, 0.5, 1])
    # Area of a triangle with base 1, height 1 is 0.5
    assert np.isclose(compute_auc_trapezoid(x, y), 0.5)


def test_compute_roc_curve():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.35, 0.8])
    fpr, tpr, thresholds = compute_roc_curve(y_true, y_prob)
    assert len(fpr) == len(tpr) == len(thresholds)
    # Check bounds
    assert fpr[0] == 0 and fpr[-1] == 1
    assert tpr[0] == 0 and tpr[-1] == 1


def test_compute_calibration_curve():
    y_true = np.array([0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.7, 0.8, 0.9])
    mean_preds, frac_pos, counts = compute_calibration_curve(y_true, y_prob, n_bins=2)
    assert len(mean_preds) > 0
    assert len(frac_pos) > 0
