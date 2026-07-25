"""
Page 05 — ML Intelligence (Real Models)
=========================================
Presents 3 production-grade ML models trained on verified data signals:
  Model A: Property Price Forecasting
  Model B: Premium Listing Detector
  Model C: Buyer Segment Classifier
"""

import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import BRAND_ACCENT, BRAND_BG, BRAND_CARD, fmt_money, fmt_num
from src.utils.data_loader import load_model_a_metrics, load_model_b_metrics, load_model_c_metrics

ROOT = Path(__file__).resolve().parent.parent.parent
ML_DIR = ROOT / "data_after_running" / "dashboard_assets" / "ml"


# ─── CSS ──────────────────────────────────────────────────────────────────────
def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

st.markdown(
    """
<div class="page-header">
  <h1>🤖 ML Intelligence — Real Models</h1>
  <p class="subtitle">Property Price Forecasting · Premium Listing Detector · Buyer Segment Classifier</p>
</div>
""",
    unsafe_allow_html=True,
)


def _load_csv(path):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


# ─── Load artifacts ────────────────────────────────────────────────────────────
m_a = load_model_a_metrics()
m_b = load_model_b_metrics()
m_c = load_model_c_metrics()

shap_a = _load_csv(ML_DIR / "model_a_shap_global.csv")
shap_b = _load_csv(ML_DIR / "model_b_shap_global.csv")
shap_c = _load_csv(ML_DIR / "model_c_shap_global.csv")
preds_b = _load_csv(ML_DIR / "model_b_predictions.csv")
preds_c = _load_csv(ML_DIR / "model_c_predictions.csv")


# ─── Model was not yet trained warning ────────────────────────────────────────
if not m_a and not m_b and not m_c:
    st.error(
        "⚠️ Real ML models have not been trained yet.\n\n"
        "Run: `python ml/train_models_v2.py` from the project root."
    )
    st.stop()


st.divider()

# ─── Top-line model performance summary ───────────────────────────────────────
st.markdown("### 📊 Model Performance Dashboard")
with st.expander("🛠️ Artifact Debug Panel (Trace Data)"):
    st.markdown("**Loaded File Paths:**")
    st.code(
        f"A: {ML_DIR / 'model_a_metrics.json'}\\nB: {ML_DIR / 'model_b_metrics.json'}\\nC: {ML_DIR / 'model_c_metrics.json'}"
    )
    st.markdown("**Loaded Keys & Values:**")
    st.json({"Model A": m_a, "Model B": m_b, "Model C": m_c})
col1, col2, col3 = st.columns(3)

with col1:
    r2 = m_a.get("cv_r2_mean", 0)
    mae = m_a.get("mae_usd", 0)
    color = "#2EA043" if r2 > 0.85 else ("#D29922" if r2 > 0.6 else "#F85149")
    st.markdown(
        f"""
    <div style="background:{BRAND_CARD};border:1px solid {color};border-radius:12px;padding:1.2rem;">
        <div style="color:{color};font-weight:700;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;">Model A — Property Price Forecasting</div>
        <div style="font-size:2.2rem;font-weight:800;margin:8px 0;">{r2:.3f}</div>
        <div style="color:#8B949E;font-size:0.8rem;">5-Fold CV R²</div>
        <div style="margin-top:8px;color:#C9D1D9;font-size:0.85rem;">MAE ≈ {fmt_money(mae)}</div>
        <div style="margin-top:4px;color:#8B949E;font-size:0.75rem;">Target: log(sale_price_usd)</div>
    </div>""",
        unsafe_allow_html=True,
    )

with col2:
    auc = m_b.get("cv_auc_mean", 0)
    f1_b = m_b.get("cv_f1_mean", 0)
    color_b = "#2EA043" if auc > 0.75 else ("#D29922" if auc > 0.6 else "#F85149")
    st.markdown(
        f"""
    <div style="background:{BRAND_CARD};border:1px solid {color_b};border-radius:12px;padding:1.2rem;">
        <div style="color:{color_b};font-weight:700;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;">Model B — Premium Listing Detector</div>
        <div style="font-size:2.2rem;font-weight:800;margin:8px 0;">{auc:.3f}</div>
        <div style="color:#8B949E;font-size:0.8rem;">5-Fold CV AUC</div>
        <div style="margin-top:8px;color:#C9D1D9;font-size:0.85rem;">F1: {f1_b:.3f}</div>
        <div style="margin-top:4px;color:#8B949E;font-size:0.75rem;">Target: is_premium (Binary)</div>
    </div>""",
        unsafe_allow_html=True,
    )

with col3:
    f1 = m_c.get("cv_f1_weighted_mean", 0)
    acc = m_c.get("cv_accuracy_mean", 0)
    color_c = "#2EA043" if f1 > 0.65 else ("#D29922" if f1 > 0.5 else "#F85149")
    st.markdown(
        f"""
    <div style="background:{BRAND_CARD};border:1px solid {color_c};border-radius:12px;padding:1.2rem;">
        <div style="color:{color_c};font-weight:700;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;">Model C — Buyer Segment Classifier</div>
        <div style="font-size:2.2rem;font-weight:800;margin:8px 0;">{f1:.3f}</div>
        <div style="color:#8B949E;font-size:0.8rem;">5-Fold Weighted F1</div>
        <div style="margin-top:8px;color:#C9D1D9;font-size:0.85rem;">Accuracy: {acc:.1%}</div>
        <div style="margin-top:4px;color:#8B949E;font-size:0.75rem;">Target: cluster_km (Multiclass)</div>
    </div>""",
        unsafe_allow_html=True,
    )

st.divider()

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_a, tab_c, tab_b, tab_live = st.tabs(
    [
        "🏠 Model A: Price Forecasting (Prod)",
        "🎯 Model C: Segment Classifier (Prod)",
        "🧪 Model B: Premium Detector (Exp)",
        "⚡ Live Inference",
    ]
)

# ── Tab A: Price Prediction ────────────────────────────────────────────────────
with tab_a:
    st.markdown("#### 🏠 Property Price Forecasting")
    st.info(
        f"**R² = {m_a.get('cv_r2_mean', 0):.4f}** (5-fold CV) · "
        f"**MAE ≈ ${m_a.get('mae_usd', 0):,.0f}** · "
        f"**Algorithm:** {m_a.get('winner', 'Unknown')}"
    )

    st.markdown("""
    This model predicts `log(sale_price_usd)` from property physical attributes only.
    The dominant signal is `floor_area_sqft → sale_price` (Pearson r = 0.96), augmented
    by tower-level price variation.
    **No client demographic data is used** — this is a pure property valuation model.
    """)

    if not shap_a.empty:
        col_a1, col_a2 = st.columns([1, 1])
        with col_a1:
            st.markdown("##### SHAP Feature Importance")
            fig_shap_a = px.bar(
                shap_a.head(7),
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                color="mean_abs_shap",
                color_continuous_scale="Viridis",
                title="Mean |SHAP| — Price Regressor",
            )
            fig_shap_a.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                coloraxis_showscale=False,
                yaxis={"categoryorder": "total ascending"},
            )
            st.plotly_chart(fig_shap_a, use_container_width=True)

        with col_a2:
            st.markdown("##### Production Metadata")
            st.metric("Top SHAP Feature", shap_a.iloc[0]["feature"] if len(shap_a) > 0 else "N/A")
            st.metric("Training Samples", f"{m_a.get('n_train', 0):,}")
            st.metric("CV Folds", "5")
            st.metric("CV Std", f"{m_a.get('cv_r2_std', 0):.4f}")

            params_a = m_a.get("params", {})
            if params_a:
                st.markdown("##### Hyperparameters")
                param_df = pd.DataFrame(
                    [
                        (k, str(round(v, 4) if isinstance(v, float) else v))
                        for k, v in params_a.items()
                    ],
                    columns=["Parameter", "Value"],
                )
                st.dataframe(param_df, use_container_width=True, hide_index=True)


# ── Tab B: Pricing Anomaly ────────────────────────────────────────────────────
with tab_b:
    st.markdown("#### 🧪 Premium Listing Detector (Experimental)")
    auc_c = m_b.get("cv_auc_mean", 0)
    f1c = m_b.get("cv_f1_mean", 0)
    st.warning(
        "**EXPERIMENTAL MODEL** · "
        f"**AUC = {auc_c:.4f}** · **F1 = {f1c:.4f}** (5-fold CV) · "
        f"**Algorithm:** {m_b.get('winner', 'Unknown')}"
    )
    st.markdown("""
    Detects whether a property listing is priced **above its tower+category median PSF**.
    
    > **Status: Experimental**  
    > The AUC is currently near-random (AUC ≈ 0.50). This indicates that pricing premiums 
    > are heavily driven by unobserved variables (e.g., floor height, view, renovations) 
    > rather than the base structural features. The model is retained for transparency.
    """)

    if not preds_b.empty:
        col_c1, col_c2 = st.columns([3, 2])
        with col_c1:
            st.markdown("##### Pricing Anomaly — Scatter Plot")
            # Only use up to 500 points for performance
            plot_df = preds_b.sample(min(500, len(preds_b)), random_state=42)

            # Map predictions to labels if they are just 0/1
            if "predicted_premium" in plot_df.columns:
                plot_df["Label"] = plot_df["predicted_premium"].map({1: "Premium", 0: "Standard"})
            else:
                plot_df["Label"] = "Standard"

            fig_c = px.scatter(
                plot_df,
                x="floor_area_sqft",
                y="sale_price_usd",
                color="Label",
                color_discrete_map={"Premium": "#F85149", "Standard": "#2EA043"},
                title="Listing Pricing Classification",
                labels={"floor_area_sqft": "Floor Area (sqft)", "sale_price_usd": "Sale Price ($)"},
            )
            fig_c.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_c, use_container_width=True)

        with col_c2:
            if not shap_b.empty:
                st.markdown("##### SHAP Importance")
                fig_shap_c = px.bar(
                    shap_b,
                    x="mean_abs_shap",
                    y="feature",
                    orientation="h",
                    color="mean_abs_shap",
                    color_continuous_scale="Inferno",
                    title="Mean |SHAP| — Anomaly Detector",
                )
                fig_shap_c.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    coloraxis_showscale=False,
                    yaxis={"categoryorder": "total ascending"},
                )
                st.plotly_chart(fig_shap_c, use_container_width=True)

            st.markdown("##### Production Metadata")
            st.metric("Top SHAP Feature", shap_b.iloc[0]["feature"] if len(shap_b) > 0 else "N/A")
            st.metric("Training Samples", f"{m_b.get('n_train', 0):,}")
            st.metric("CV Folds", "5")

# ── Tab C: Segment Classifier ─────────────────────────────────────────────────
with tab_c:
    st.markdown("#### 🎯 Buyer Segment Classifier")
    acc_b = m_c.get("cv_accuracy_mean", 0)
    f1_b = m_c.get("cv_f1_weighted_mean", 0)
    st.info(
        f"**Weighted F1 = {f1_b:.4f}** · **Accuracy = {acc_b:.4f}** (5-fold CV) · "
        f"**Algorithm:** {m_c.get('winner', 'Unknown')}"
    )
    st.markdown("""
    Assigns new clients to one of 4 buyer archetypes at registration time,
    **before any transaction data is available**. Uses only: age, client type,
    loan intent, acquisition purpose, satisfaction score, country, referral channel.
    """)

    col_b1, col_b2 = st.columns([1, 1])
    with col_b1:
        if not shap_c.empty:
            st.markdown("##### SHAP Feature Importance")
            fig_shap_b = px.bar(
                shap_c,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                color="mean_abs_shap",
                color_continuous_scale="Plasma",
                title="Mean |SHAP| — Segment Classifier",
            )
            fig_shap_b.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                coloraxis_showscale=False,
                yaxis={"categoryorder": "total ascending"},
            )
            st.plotly_chart(fig_shap_b, use_container_width=True)

    with col_b2:
        st.markdown("##### Production Metadata")
        st.metric("Top SHAP Feature", shap_c.iloc[0]["feature"] if len(shap_c) > 0 else "N/A")
        st.metric("Training Samples", f"{m_c.get('n_train', 0):,}")
        st.metric("CV Folds", "5")

        st.markdown("##### Segment Name Map")
        ltn = m_c.get("label_to_name", {})
        if ltn:
            seg_map_df = pd.DataFrame(
                [(k, v) for k, v in ltn.items()], columns=["Cluster ID", "Segment Name"]
            )
            st.dataframe(seg_map_df, use_container_width=True, hide_index=True)


# ── Tab Live: Real-Time Inference ─────────────────────────────────────────────
with tab_live:
    st.markdown("#### ⚡ Live Model Inference")
    st.info(
        "Score a property or new client registration using the Pydantic-validated production models."
    )

    inf_col1, inf_col2 = st.columns(2)

    with inf_col1:
        st.markdown("##### 🏠 Property Price Estimator")
        area = st.slider("Floor Area (sqft)", 500, 1800, 1000)
        tower = st.selectbox("Tower Number", list(range(1, 21)), index=4)
        unit_num = st.slider("Unit Number", 1, 70, 25)
        unit_cat = st.radio("Unit Type", ["Apartment", "Office"], horizontal=True)
        txn_yr = st.selectbox("Transaction Year", [2024, 2025, 2026], index=1)

        if st.button("🔮 Estimate Price", type="primary"):
            try:
                sys.path.insert(0, str(ROOT))
                from src.serving.inference import score_property_price

                input_data = {
                    "floor_area_sqft": area,
                    "tower_number": tower,
                    "unit_number": unit_num,
                    "unit_category": unit_cat,
                    "txn_month": 6,
                    "txn_year": txn_yr,
                }
                result = score_property_price(input_data)

                if "error" in result:
                    st.error(f"Validation Error: {result['details']}")
                else:
                    st.success(f"**Estimated Price: {fmt_money(result['predicted_price_usd'])}**")
                    st.metric("Price per sqft", f"${result['predicted_price_per_sqft']:,.2f}")
                    st.metric(
                        "Historical Error Band (Low)", fmt_money(result["confidence_interval_low"])
                    )
                    st.metric(
                        "Historical Error Band (High)",
                        fmt_money(result["confidence_interval_high"]),
                    )
            except Exception as e:
                st.error(f"Inference error: {e}")

    with inf_col2:
        st.markdown("##### 📈 Premium Listing Check")
        area2 = st.slider("Floor Area (sqft) ", 500, 1800, 900)
        tower2 = st.selectbox("Tower Number ", list(range(1, 21)), index=9)
        unit_num2 = st.slider("Unit Number ", 1, 70, 15)
        unit_cat2 = st.radio("Unit Type ", ["Apartment", "Office"], horizontal=True)

        if st.button("🔍 Check Pricing", type="primary"):
            try:
                sys.path.insert(0, str(ROOT))
                from src.serving.inference import score_pricing_anomaly

                input_data2 = {
                    "floor_area_sqft": area2,
                    "tower_number": tower2,
                    "unit_number": unit_num2,
                    "unit_category": unit_cat2,
                    "txn_month": 6,
                    "txn_year": 2025,
                }
                result2 = score_pricing_anomaly(input_data2)
                if "error" in result2:
                    st.error(f"Validation Error: {result2['details']}")
                else:
                    label = result2["label"]
                    prob = result2["premium_probability"]
                    color_map = {"Premium": "🔴", "Standard": "🟢", "Borderline": "🟡"}
                    st.success(f"{color_map.get(label,'⚪')} **{label}** (confidence: {prob:.1%})")
                    if result2["tower_benchmark_psf"]:
                        st.metric("Tower Median PSF", f"${result2['tower_benchmark_psf']:,.2f}")
            except Exception as e:
                st.error(f"Inference error: {e}")
