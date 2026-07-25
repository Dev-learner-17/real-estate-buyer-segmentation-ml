"""
utils/metrics.py
================
Statistical metrics for model monitoring:
  - PSI (Population Stability Index)
  - Feature drift detection
  - Prediction drift
  - Threshold optimisation (F1, Youden's J)
  - ROC / PR curve data
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── PSI Calculation ───────────────────────────────────────────────────────────
def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    buckets: int | None = None,
    eps: float = 1e-6,
) -> float:
    """
    Compute Population Stability Index between two distributions.

    PSI < 0.10  → No significant change (Green)
    PSI 0.10–0.20 → Slight change (Yellow)
    PSI > 0.20  → Significant shift (Red)
    """
    if buckets is not None:
        n_bins = buckets
    breakpoints = np.linspace(
        min(expected.min(), actual.min()),
        max(expected.max(), actual.max()) + eps,
        n_bins + 1,
    )
    exp_counts = np.histogram(expected, bins=breakpoints)[0]
    act_counts = np.histogram(actual, bins=breakpoints)[0]

    exp_pct = exp_counts / (exp_counts.sum() + eps)
    act_pct = act_counts / (act_counts.sum() + eps)

    # Clip zeros
    exp_pct = np.clip(exp_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)

    psi = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(round(psi, 6))


def psi_status(psi: float) -> tuple[str, str]:
    """Return (status_label, color) for a PSI value."""
    if psi < 0.10:
        return ("Stable", "#2EA043")
    elif psi < 0.20:
        return ("Slight Drift", "#D29922")
    else:
        return ("Significant", "#F85149")


def compute_feature_psi(
    df_ref: pd.DataFrame,
    df_cur: pd.DataFrame,
    features: list[str],
) -> pd.DataFrame:
    """Compute PSI for each numeric feature between reference and current splits."""
    rows = []
    for feat in features:
        if feat not in df_ref.columns or feat not in df_cur.columns:
            continue
        ref_vals = df_ref[feat].dropna().values.astype(float)
        cur_vals = df_cur[feat].dropna().values.astype(float)
        if len(ref_vals) < 10 or len(cur_vals) < 10:
            continue
        psi_val = compute_psi(ref_vals, cur_vals)
        status, color = psi_status(psi_val)
        rows.append(
            {
                "feature": feat,
                "psi": psi_val,
                "status": status,
                "color": color,
                "ref_mean": ref_vals.mean(),
                "cur_mean": cur_vals.mean(),
                "mean_shift": cur_vals.mean() - ref_vals.mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


# ── ROC Curve ─────────────────────────────────────────────────────────────────
def compute_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_thresholds: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (fpr, tpr, thresholds).
    Pure numpy — no sklearn dependency.
    """
    thresholds = np.linspace(1, 0, n_thresholds)
    tprs, fprs = [], []
    pos = (y_true == 1).sum()
    neg = (y_true == 0).sum()
    if pos == 0 or neg == 0:
        return np.array([0, 1]), np.array([0, 1]), thresholds
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        tprs.append(tp / pos)
        fprs.append(fp / neg)
    return np.array(fprs), np.array(tprs), thresholds


def compute_auc_trapezoid(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Trapezoidal AUC from (fpr, tpr) arrays."""
    order = np.argsort(fpr)
    trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))
    assert trapezoid is not None, "NumPy trapezoid integration function not found."
    return float(trapezoid(tpr[order], fpr[order]))


# ── PR Curve ──────────────────────────────────────────────────────────────────
def compute_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_thresholds: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (precision, recall, thresholds)."""
    thresholds = np.linspace(0, 1, n_thresholds)
    precisions, recalls = [], []
    pos = (y_true == 1).sum()
    if pos == 0:
        return np.array([0, 1]), np.array([0, 0]), thresholds
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / pos
        precisions.append(prec)
        recalls.append(rec)
    return np.array(precisions), np.array(recalls), thresholds


# ── Calibration Curve ─────────────────────────────────────────────────────────
def compute_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (mean_predicted, fraction_positives, bin_counts)."""
    bins = np.linspace(0, 1, n_bins + 1)
    mean_preds, frac_pos, counts = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        mean_preds.append(y_prob[mask].mean())
        frac_pos.append(y_true[mask].mean())
        counts.append(mask.sum())
    return np.array(mean_preds), np.array(frac_pos), np.array(counts)


# ── Lift / Gains ──────────────────────────────────────────────────────────────
def compute_lift_gains(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> pd.DataFrame:
    """
    Compute cumulative lift and gains table.
    Returns DataFrame with columns: decile, n, n_pos, cum_pos_pct, lift, gains.
    """
    df = pd.DataFrame({"y": y_true, "p": y_prob})
    df = df.sort_values("p", ascending=False).reset_index(drop=True)
    df["decile"] = pd.qcut(df.index, q=10, labels=False) + 1
    total_pos = y_true.sum()

    rows = []
    for d in range(1, 11):
        sub = df[df["decile"] <= d]
        n_total = len(sub)
        n_pos = sub["y"].sum()
        gains = n_pos / total_pos * 100 if total_pos > 0 else 0
        lift = (n_pos / n_total) / (total_pos / len(df)) if (n_total > 0 and total_pos > 0) else 1.0
        rows.append(
            {
                "decile": d,
                "n": n_total,
                "n_pos": int(n_pos),
                "gains_pct": round(gains, 2),
                "lift": round(lift, 4),
                "pct_population": d * 10,
            }
        )
    return pd.DataFrame(rows)


# ── Threshold Optimisation ────────────────────────────────────────────────────
def optimise_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1",
) -> tuple[float, float]:
    """
    Find optimal classification threshold.
    metric: 'f1' | 'youden' | 'precision' | 'recall'
    Returns (best_threshold, best_score).
    """
    thresholds = np.linspace(0.01, 0.99, 200)
    best_t, best_s = 0.5, 0.0
    pos = (y_true == 1).sum()

    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        fn = ((pred == 0) & (y_true == 1)).sum()
        tn = ((pred == 0) & (y_true == 0)).sum()

        if metric == "f1":
            prec = tp / (tp + fp + 1e-9)
            rec = tp / (pos + 1e-9)
            score = 2 * prec * rec / (prec + rec + 1e-9)
        elif metric == "youden":
            tpr = tp / (pos + 1e-9)
            fpr = fp / (len(y_true) - pos + 1e-9)
            score = tpr - fpr
        elif metric == "precision":
            score = tp / (tp + fp + 1e-9)
        elif metric == "recall":
            score = tp / (pos + 1e-9)
        else:
            score = 0.0

        if score > best_s:
            best_s, best_t = score, t

    return best_t, best_s
