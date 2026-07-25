"""
ml/inference.py
===============
Production inference pipeline for Parcl ML models.
Includes:
- Pydantic data contracts for strict input validation
- JSONL inference logging
- Integration with MLflow Model Registry for fetching Production models.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from src.data.schema import PropertyInput, ClientInput
from src.models.registry import get_latest_model_version

ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT / "data_after_running" / "dashboard_assets" / "ml"
LOGS_DIR = ROOT / "data_after_running" / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
INFERENCE_LOG_FILE = LOGS_DIR / "inference_logs.jsonl"


def _log_inference(model_name: str, inputs: dict, outputs: dict, confidence: float | None = None):
    """Log inference request to JSONL for drift monitoring."""
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "model_name": model_name,
        "inputs": inputs,
        "outputs": outputs,
        "confidence": confidence,
    }
    with open(INFERENCE_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")


def _load_model(fallback_filename: str, registry_name: str | None = None) -> Any:
    """Attempt to load from MLflow registry first, fallback to local pickle."""
    if registry_name:
        import mlflow
        from src.models.registry import MLFLOW_TRACKING_URI

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        try:
            # Check if there's a production model
            prod_v = get_latest_model_version(registry_name, stage="Production")
            if prod_v:
                model_uri = f"models:/{registry_name}/Production"
                return mlflow.pyfunc.load_model(model_uri)
        except Exception as e:
            print(f"Failed to load from registry: {e}. Falling back to local.")
            pass

    p = ML_DIR / fallback_filename
    if not p.exists():
        raise FileNotFoundError(
            f"Artifact {fallback_filename} not found. Run: python ml/train_models_v2.py"
        )
    return joblib.load(p)


def score_property_price(input_data: dict) -> dict:
    """
    Predict sale price for a property listing using Pydantic validation.
    """
    # 1. Contract Validation
    try:
        validated = PropertyInput(**input_data)
    except ValidationError as e:
        return {"error": "Validation Error", "details": e.errors()}

    # 2. Feature Engineering
    unit_is_office = int(validated.unit_category == "Office")
    txn_month_sin = np.sin(2 * np.pi * validated.txn_month / 12)
    txn_month_cos = np.cos(2 * np.pi * validated.txn_month / 12)
    log_area = np.log1p(validated.floor_area_sqft)

    X = pd.DataFrame(
        [
            {
                "floor_area_sqft": validated.floor_area_sqft,
                "log_area": log_area,
                "unit_is_office": unit_is_office,
                "tower_number": validated.tower_number,
                "unit_number": validated.unit_number,
                "txn_month_sin": txn_month_sin,
                "txn_month_cos": txn_month_cos,
                "txn_year": validated.txn_year,
            }
        ]
    )

    # 3. Model Inference
    model = _load_model("model_a_flagship.pkl", registry_name="flagship_price_model")

    # Scikit-learn/XGBoost compatibility for single prediction
    log_price = float(model.predict(X)[0])
    price = float(np.expm1(log_price))

    # Load residual-based interval from training metrics
    mae_usd = 27000  # Default fallback
    meta_path = ML_DIR / "model_a_metrics.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
            mae_usd = meta.get("mae_usd", mae_usd)

    # 4. Result Formatting
    result = {
        "predicted_price_usd": round(price, 2),
        "confidence_interval_low": round(price - mae_usd, 2),
        "confidence_interval_high": round(price + mae_usd, 2),
        "predicted_price_per_sqft": round(price / validated.floor_area_sqft, 2),
    }

    # 5. Logging
    _log_inference("Property Price Forecasting", validated.model_dump(), result, confidence=None)

    return result


def score_client_segment(input_data: dict) -> dict:
    """
    Predict buyer segment for a new client using Pydantic validation.
    """
    try:
        validated = ClientInput(**input_data)
    except ValidationError as e:
        return {"error": "Validation Error", "details": e.errors()}

    model = _load_model("model_c_segment_classifier.pkl")
    enc = _load_model("model_c_encoder.pkl")

    age_group = validated.age_group
    if age_group is None:
        if validated.age < 30:
            age_group = "<30"
        elif validated.age < 40:
            age_group = "30-40"
        elif validated.age < 50:
            age_group = "40-50"
        elif validated.age < 60:
            age_group = "50-60"
        else:
            age_group = "60+"

    cat_cols = ["country", "referral_channel", "age_group"]

    # Needs to match training exactly
    X = pd.DataFrame(
        [
            {
                "age": validated.age,
                "satisfaction_score": validated.satisfaction_score,
                "corp_flag": validated.corp_flag,
                "loan_flag": validated.loan_flag,
                "gender_flag": validated.gender_flag,
                "invest_intent": validated.invest_intent,
                "country": validated.country,
                "referral_channel": validated.referral_channel,
                "age_group": age_group,
            }
        ]
    )
    X[cat_cols] = enc.transform(X[cat_cols])

    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]

    meta_path = ML_DIR / "model_c_metrics.json"
    label_map = {}
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        label_map = {int(k): v for k, v in meta.get("label_to_name", {}).items()}

    confidence = round(float(proba[pred]), 4)
    result = {
        "predicted_segment_id": pred,
        "predicted_segment_name": label_map.get(pred, f"Segment {pred}"),
        "class_probabilities": {
            label_map.get(i, f"Segment {i}"): round(float(p), 4) for i, p in enumerate(proba)
        },
        "confidence": confidence,
    }

    _log_inference(
        "Buyer Segment Classifier", validated.model_dump(), result, confidence=confidence
    )

    return result


def score_pricing_anomaly(input_data: dict) -> dict:
    """
    Predict if property is a pricing anomaly using Pydantic validation.
    """
    try:
        validated = PropertyInput(**input_data)
    except ValidationError as e:
        return {"error": "Validation Error", "details": e.errors()}

    model = _load_model("model_b_premium_detector.pkl")
    tower_medians: pd.DataFrame = _load_model("tower_cat_medians.pkl")

    unit_is_office = int(validated.unit_category == "Office")
    txn_month_sin = np.sin(2 * np.pi * validated.txn_month / 12)
    txn_month_cos = np.cos(2 * np.pi * validated.txn_month / 12)
    log_area = np.log1p(validated.floor_area_sqft)

    X = pd.DataFrame(
        [
            {
                "floor_area_sqft": validated.floor_area_sqft,
                "log_area": log_area,
                "unit_is_office": unit_is_office,
                "tower_number": validated.tower_number,
                "unit_number": validated.unit_number,
                "txn_month_sin": txn_month_sin,
                "txn_month_cos": txn_month_cos,
                "txn_year": validated.txn_year,
            }
        ]
    )

    prob = float(model.predict_proba(X)[0][1])
    label = "Premium" if prob >= 0.6 else ("Standard" if prob <= 0.4 else "Borderline")

    # Look up tower benchmark
    benchmark_row = tower_medians[
        (tower_medians["tower_number"] == validated.tower_number)
        & (tower_medians["unit_category"] == validated.unit_category)
    ]
    benchmark_psf = (
        float(benchmark_row["tower_cat_median_psf"].values[0]) if len(benchmark_row) > 0 else None
    )

    result = {
        "is_premium": prob >= 0.5,
        "premium_probability": round(prob, 4),
        "label": label,
        "tower_benchmark_psf": round(benchmark_psf, 2) if benchmark_psf else None,
    }

    _log_inference(
        "Pricing Anomaly Detector", validated.model_dump(), result, confidence=round(prob, 4)
    )

    return result
