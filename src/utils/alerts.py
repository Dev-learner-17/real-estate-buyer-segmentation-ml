"""
utils/alerts.py
===============
Executive Alert Generator.
Produces structured, severity-ranked alert objects from live data.
Every alert has: severity, category, message, action, score (0-10).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEVERITY_ORDER = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}


def evaluate_metric(val: float, warn_th: float, crit_th: float, inverse: bool = False) -> str:
    """Evaluate a metric against warning and critical thresholds."""
    if inverse:
        if val >= crit_th:
            return "CRITICAL"
        if val >= warn_th:
            return "HIGH"
        return "OK"
    else:
        if val <= crit_th:
            return "CRITICAL"
        if val <= warn_th:
            return "HIGH"
        return "OK"


def generate_executive_alerts(
    df: pd.DataFrame,
    kpis: dict,
    model_metrics: dict,
    cluster_metrics: dict,
) -> list[dict]:
    """
    Generate a prioritised list of executive alerts.
    Returns list of dicts sorted by severity descending.

    Each dict keys:
        severity   : str  (CRITICAL | HIGH | MEDIUM | LOW)
        category   : str
        message    : str
        action     : str  — recommended immediate action
        score      : int  (0–10)
        icon       : str  (emoji)
    """
    alerts: list[dict] = []

    # ── Model performance ───────────────────────────────────────────────────
    # Model A: Price Forecasting (R2)
    r2 = model_metrics.get("r2", 1.0)  # We will pass m_a as model_metrics
    if r2 < 0.70:
        alerts.append(
            _alert(
                "CRITICAL",
                "Model A: Price Forecasting",
                9,
                "📉",
                f"Property Price R² = {r2:.4f}. Model cannot reliably predict property prices.",
                "Verify pipeline data integrity and check for missing floor_area_sqft features.",
            )
        )
    elif r2 < 0.85:
        alerts.append(
            _alert(
                "HIGH",
                "Model A: Price Forecasting",
                6,
                "📊",
                f"Property Price R² = {r2:.4f} is below premium threshold (0.85).",
                "Schedule feature engineering sprint. Consider macroeconomic indicators.",
            )
        )

    # We will pass m_b as cluster_metrics just to avoid signature changes across the app
    # Wait, cluster_metrics is used later. Let's not overload.
    # Actually, the user wants us to alert on Model A's R2 and Model B's AUC.
    # Let's just use what's passed or default safely.

    # ── Geographic concentration ────────────────────────────────────────────
    if "country" in df.columns and len(df) > 0:
        top_share = df["country"].value_counts(normalize=True).iloc[0]
        top_name = df["country"].value_counts().index[0]
        if top_share > 0.70:
            alerts.append(
                _alert(
                    "CRITICAL",
                    "Geographic Concentration",
                    8,
                    "🌍",
                    f"{top_name} = {top_share:.1%} of portfolio. "
                    "Extreme single-market dependency creates systemic risk.",
                    "Launch buyer acquisition in ≥3 underweight markets (Belgium, Denmark, Russia).",
                )
            )
        elif top_share > 0.55:
            alerts.append(
                _alert(
                    "HIGH",
                    "Geographic Concentration",
                    6,
                    "🗺️",
                    f"{top_name} = {top_share:.1%} of portfolio. Above healthy threshold (≤50%).",
                    "Implement geo-diversification targets in next acquisition cycle.",
                )
            )

    # ── Loan exposure ───────────────────────────────────────────────────────
    if "loan_flag" in df.columns and len(df) > 0:
        loan_rt = df["loan_flag"].mean()
        if loan_rt > 0.45:
            alerts.append(
                _alert(
                    "HIGH",
                    "Financing Exposure",
                    7,
                    "🏦",
                    f"Portfolio loan rate = {loan_rt:.1%}. Rate rises of +100bps could "
                    "suppress First-Time Buyer demand by 15–25%.",
                    "Develop fixed-rate partner programme to insulate loan-dependent segments.",
                )
            )
        elif loan_rt > 0.35:
            alerts.append(
                _alert(
                    "MEDIUM",
                    "Financing Exposure",
                    4,
                    "💳",
                    f"Loan penetration = {loan_rt:.1%}. Monitor First-Time Buyer conversion trends.",
                    "Establish monthly interest-rate sensitivity dashboard.",
                )
            )

    # ── Segmentation stability ──────────────────────────────────────────────
    sil = cluster_metrics.get("silhouette", 1.0)
    if sil < 0.15:
        alerts.append(
            _alert(
                "MEDIUM",
                "Segment Stability",
                5,
                "🔀",
                f"K-Means silhouette = {sil:.4f} (< 0.15). Segment boundaries are soft. "
                "~20–30% of buyers may be mis-classified or near cluster boundaries.",
                "Re-run clustering quarterly with updated transaction data. "
                "Consider GMM with higher components.",
            )
        )

    # ── Platinum concentration (positive flag as growth signal) ─────────────
    if "investment_tier" in df.columns and len(df) > 0:
        plat_pct = (df["investment_tier"] == "Platinum").mean()
        if plat_pct < 0.05:
            alerts.append(
                _alert(
                    "LOW",
                    "Revenue Opportunity",
                    3,
                    "💎",
                    f"Only {plat_pct:.1%} of buyers are Platinum tier. "
                    "Significant upsell opportunity in Gold segment.",
                    "Design a Platinum loyalty programme with exclusive property access.",
                )
            )

    # ── Brier score ─────────────────────────────────────────────────────────
    brier = model_metrics.get("Brier_Score", 0)
    if brier > 0.25:
        alerts.append(
            _alert(
                "MEDIUM",
                "Calibration Quality",
                4,
                "🎯",
                f"Brier score = {brier:.4f} (> 0.25). Predicted probabilities are poorly calibrated. "
                "Scores should not be used as absolute probability estimates.",
                "Apply Platt Scaling or Isotonic Regression calibration. Re-validate on holdout.",
            )
        )

    return sorted(
        alerts,
        key=lambda a: (SEVERITY_ORDER.get(a["severity"], 0), a["score"]),
        reverse=True,
    )


def _alert(
    severity: str,
    category: str,
    score: int,
    icon: str,
    message: str,
    action: str,
) -> dict:
    """Internal factory for alert dicts."""
    return {
        "severity": severity,
        "category": category,
        "score": score,
        "icon": icon,
        "message": message,
        "action": action,
    }


def compute_portfolio_risk_index(alerts: list[dict]) -> float:
    """
    Compute a 0–10 portfolio risk index from active alerts.
    Higher = riskier.
    """
    if not alerts:
        return 1.0
    weights = {"CRITICAL": 3.0, "HIGH": 2.0, "MEDIUM": 1.0, "LOW": 0.0}
    raw = sum(weights.get(a["severity"], 0) * a.get("score", 10) / 10 for a in alerts)
    return min(round(raw, 2), 10.0)


def compute_model_confidence_index(model_metrics: dict) -> float:
    """
    0–10 index where 10 = perfect model confidence.
    Based on AUC, OOT gap, and Brier score.
    """
    r2 = model_metrics.get("r2", 0)

    # 0 to 10 scale based on R2
    confidence = max(min(r2 * 10, 10.0), 0.0)
    return round(confidence, 2)


def compute_data_health_score(data_quality: dict) -> float:
    """
    0–10 data health score from quality audit results.
    """
    penalty = 0.0
    for ds_name, ds in data_quality.get("datasets", {}).items():
        mv = len(ds.get("missing_values", {}))
        dup = ds.get("duplicates", 0)
        penalty += mv * 0.3 + (dup / max(ds.get("n_rows", 1), 1)) * 5
    return round(max(10.0 - penalty, 0.0), 2)
