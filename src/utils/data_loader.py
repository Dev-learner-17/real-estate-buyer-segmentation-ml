"""
utils/data_loader.py
====================
All @st.cache_data loaders + safe_load utilities.
Every load function is cached (TTL=3600) and has a safe fallback.
Never raises — always returns a sane default.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import streamlit as st

from src.config.settings import (
    P_KPI,
    P_DATA,
    P_CLUSTERING,
    P_ML,
    P_SHAP,
    P_GEO,
    P_INSIGHTS,
    P_METADATA,
    P_EXPORTS,
)

log = logging.getLogger(__name__)


# ─── Safe primitives ──────────────────────────────────────────────────────────
def safe_load_csv(path: Path, **kwargs) -> pd.DataFrame:
    """
    Load a CSV with graceful fallback to empty DataFrame.
    Logs a warning on failure — never raises.
    """
    try:
        return pd.read_csv(path, **kwargs)
    except Exception as exc:
        log.warning("safe_load_csv: could not load %s — %s", path, exc)
        return pd.DataFrame()


def safe_load_json(path: Path) -> dict:
    """
    Load JSON with graceful fallback to empty dict.
    Logs a warning on failure — never raises.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:
        log.warning("safe_load_json: could not load %s — %s", path, exc)
        return {}


def safe_load_html(path: Path) -> str:
    """Load HTML file with graceful fallback."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return "<p style='color:gray;padding:20px'>Chart not available.</p>"


# ─── Cached JSON loaders ──────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_kpis() -> dict:
    return safe_load_json(P_KPI / "executive_kpis.json")


@st.cache_data(ttl=3600)
def load_cluster_metrics() -> dict:
    return safe_load_json(P_CLUSTERING / "cluster_metrics.json")


@st.cache_data(ttl=3600)
def load_model_a_metrics() -> dict:
    return safe_load_json(P_ML / "model_a_metrics.json")


@st.cache_data(ttl=3600)
def load_model_b_metrics() -> dict:
    return safe_load_json(P_ML / "model_b_metrics.json")


@st.cache_data(ttl=3600)
def load_model_c_metrics() -> dict:
    return safe_load_json(P_ML / "model_c_metrics.json")


@st.cache_data(ttl=3600)
def load_real_ml_metadata() -> dict:
    return safe_load_json(P_ML / "real_ml_metadata.json")


@st.cache_data(ttl=3600)
def load_drift_summary(model_name: str) -> dict:
    safe_name = model_name.lower().replace(" ", "_").replace("[", "").replace("]", "")
    DRIFT_DIR = (
        Path(__file__).resolve().parent.parent.parent
        / "data_after_running"
        / "dashboard_assets"
        / "drift"
    )
    return safe_load_json(DRIFT_DIR / f"{safe_name}_drift_summary.json")


@st.cache_data(ttl=3600)
def load_executive_insights() -> dict:
    return safe_load_json(P_INSIGHTS / "executive_insights.json")


@st.cache_data(ttl=3600)
def load_executive_story() -> dict:
    return safe_load_json(P_INSIGHTS / "executive_story.json")


@st.cache_data(ttl=3600)
def load_data_quality() -> dict:
    return safe_load_json(P_METADATA / "data_quality.json")


@st.cache_data(ttl=3600)
def load_pipeline_metadata() -> dict:
    return safe_load_json(P_METADATA / "pipeline_metadata.json")


# ─── Cached CSV loaders ───────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_full_dataset() -> pd.DataFrame:
    return safe_load_csv(P_EXPORTS / "full_buyer_dataset.csv")


@st.cache_data(ttl=3600)
def load_segment_summary() -> pd.DataFrame:
    return safe_load_csv(P_EXPORTS / "segment_summary_bi.csv")


@st.cache_data(ttl=3600)
def load_prediction_sample() -> pd.DataFrame:
    return safe_load_csv(P_ML / "prediction_sample.csv")


@st.cache_data(ttl=3600)
def load_feature_importance() -> pd.DataFrame:
    return safe_load_csv(P_ML / "feature_importance.csv")


@st.cache_data(ttl=3600)
def load_optuna_trials() -> pd.DataFrame:
    return safe_load_csv(P_ML / "optuna_trials.csv")


@st.cache_data(ttl=3600)
def load_shap_importance() -> pd.DataFrame:
    return safe_load_csv(P_SHAP / "shap_importance.csv")


@st.cache_data(ttl=3600)
def load_shap_summary() -> pd.DataFrame:
    return safe_load_csv(P_SHAP / "shap_summary.csv")


@st.cache_data(ttl=3600)
def load_shap_dependence() -> pd.DataFrame:
    return safe_load_csv(P_SHAP / "shap_dependence_ready.csv")


@st.cache_data(ttl=3600)
def load_shap_interactions() -> pd.DataFrame:
    return safe_load_csv(P_SHAP / "shap_interactions.csv")


@st.cache_data(ttl=3600)
def load_top_drivers() -> pd.DataFrame:
    return safe_load_csv(P_SHAP / "top_drivers.csv")


@st.cache_data(ttl=3600)
def load_country_summary() -> pd.DataFrame:
    return safe_load_csv(P_GEO / "country_summary.csv")


@st.cache_data(ttl=3600)
def load_country_revenue() -> pd.DataFrame:
    return safe_load_csv(P_GEO / "country_revenue.csv")


@st.cache_data(ttl=3600)
def load_country_segments() -> pd.DataFrame:
    return safe_load_csv(P_GEO / "country_segments.csv")


@st.cache_data(ttl=3600)
def load_geo_dashboard() -> pd.DataFrame:
    return safe_load_csv(P_GEO / "geo_dashboard.csv")


@st.cache_data(ttl=3600)
def load_cluster_centroids() -> pd.DataFrame:
    return safe_load_csv(P_CLUSTERING / "cluster_centroids.csv")


@st.cache_data(ttl=3600)
def load_cluster_feature_importance() -> pd.DataFrame:
    return safe_load_csv(P_CLUSTERING / "cluster_feature_importance.csv")


@st.cache_data(ttl=3600)
def load_cluster_heatmap() -> pd.DataFrame:
    return safe_load_csv(P_CLUSTERING / "cluster_heatmap_ready.csv")


@st.cache_data(ttl=3600)
def load_cluster_radar() -> pd.DataFrame:
    return safe_load_csv(P_CLUSTERING / "cluster_radar_ready.csv")


@st.cache_data(ttl=3600)
def load_age_distribution() -> pd.DataFrame:
    return safe_load_csv(P_DATA / "age_distribution.csv")


@st.cache_data(ttl=3600)
def load_price_distribution() -> pd.DataFrame:
    return safe_load_csv(P_DATA / "price_distribution.csv")


@st.cache_data(ttl=3600)
def load_area_distribution() -> pd.DataFrame:
    return safe_load_csv(P_DATA / "area_distribution.csv")


@st.cache_data(ttl=3600)
def load_rfm_distribution() -> pd.DataFrame:
    return safe_load_csv(P_DATA / "rfm_distribution.csv")


@st.cache_data(ttl=3600)
def load_feature_dictionary() -> pd.DataFrame:
    return safe_load_csv(P_METADATA / "feature_dictionary.csv")


@st.cache_data(ttl=3600)
def load_geo_pivot() -> pd.DataFrame:
    return safe_load_csv(P_EXPORTS / "geo_segment_pivot.csv")


# ─── HTML loaders ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_html(path: Path) -> str:
    return safe_load_html(path)


# ─── Download helpers ─────────────────────────────────────────────────────────
def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert DataFrame to UTF-8 encoded CSV bytes for st.download_button."""
    return df.to_csv(index=False).encode("utf-8")


def json_to_bytes(data: dict | list) -> bytes:
    """Convert dict/list to pretty-printed UTF-8 JSON bytes."""
    return json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
