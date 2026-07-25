"""
Page 06 — Model Health & MLOps
==============================
Monitoring dashboard for model versions, drift detection,
inference volume, and data quality.
"""

import sys
import json
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dashboard"))

try:
    from src.models.registry import get_latest_model_version, rollback_model

    _registry_available = True
except Exception as _reg_err:
    _registry_available = False
    _registry_error = str(_reg_err)

    def get_latest_model_version(name, stage="Production"):
        return None

    def rollback_model(name):
        return False


from src.config.settings import BRAND_ACCENT, BRAND_BG, BRAND_CARD

ML_DIR = ROOT / "data_after_running" / "dashboard_assets" / "ml"
DRIFT_DIR = ROOT / "data_after_running" / "dashboard_assets" / "drift"
LOGS_DIR = ROOT / "data_after_running" / "logs"


def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

st.markdown(
    """
<div class="page-header">
  <h1>📡 Model Monitoring & Health</h1>
  <p class="subtitle">Production Registry · Drift Monitoring · Inference Logging</p>
</div>
""",
    unsafe_allow_html=True,
)

# ─── Load Data ──────────────────────────────────────────────────────────────


@st.cache_data(ttl=60)
def load_metadata():
    p = ML_DIR / "real_ml_metadata.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=60)
def load_drift_summaries():
    summaries = {}
    if DRIFT_DIR.exists():
        for p in DRIFT_DIR.glob("*_drift_summary.json"):
            with open(p) as f:
                data = json.load(f)
                summaries[data.get("model", "Unknown")] = data
    return summaries


@st.cache_data(ttl=60)
def load_inference_logs():
    p = LOGS_DIR / "inference_logs.jsonl"
    if not p.exists():
        return pd.DataFrame()
    records = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except:
                    pass
    df = pd.DataFrame(records)
    if not df.empty and "timestamp" in df:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


meta = load_metadata()
drift = load_drift_summaries()
logs_df = load_inference_logs()

# ─── KPI Row ────────────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)

total_inferences = len(logs_df)
drift_detected_count = sum(1 for d in drift.values() if d.get("dataset_drift", False))
last_trained = meta.get("generated_at", "Unknown")[:10] if meta else "Never"

with col1:
    st.markdown(
        f"""
    <div style="background:{BRAND_CARD};padding:1.5rem;border-radius:12px;border:1px solid #30363D;">
        <div style="color:#8B949E;font-size:0.9rem;font-weight:600;text-transform:uppercase;">Total Inferences</div>
        <div style="font-size:2rem;font-weight:800;color:#58A6FF;">{total_inferences:,}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

with col2:
    color = "#F85149" if drift_detected_count > 0 else "#2EA043"
    status = "DRIFT DETECTED" if drift_detected_count > 0 else "HEALTHY"
    st.markdown(
        f"""
    <div style="background:{BRAND_CARD};padding:1.5rem;border-radius:12px;border:1px solid {color};">
        <div style="color:#8B949E;font-size:0.9rem;font-weight:600;text-transform:uppercase;">Drift Status</div>
        <div style="font-size:1.8rem;font-weight:800;color:{color};">{status}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        f"""
    <div style="background:{BRAND_CARD};padding:1.5rem;border-radius:12px;border:1px solid #30363D;">
        <div style="color:#8B949E;font-size:0.9rem;font-weight:600;text-transform:uppercase;">Last Retraining</div>
        <div style="font-size:1.8rem;font-weight:800;color:#C9D1D9;">{last_trained}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

with col4:
    biggest_missing = "None (100% Valid)"
    if not logs_df.empty:
        # Example logic for biggest missing: check if any fields have nulls in inputs
        missing_counts = {}
        for inputs in logs_df["inputs"]:
            for k, v in inputs.items():
                if v is None:
                    missing_counts[k] = missing_counts.get(k, 0) + 1
        if missing_counts:
            biggest_missing = max(missing_counts, key=missing_counts.get)

    st.markdown(
        f"""
    <div style="background:{BRAND_CARD};padding:1.5rem;border-radius:12px;border:1px solid #30363D;">
        <div style="color:#8B949E;font-size:0.9rem;font-weight:600;text-transform:uppercase;">Biggest Missing Item</div>
        <div style="font-size:1.5rem;font-weight:800;color:#D29922;">{biggest_missing}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

st.divider()

# ─── Registry & Rollback ───────────────────────────────────────────────────

st.markdown("### 🗄️ MLflow Model Registry")
st.markdown("Current production models serving live traffic.")

models_to_check = {
    "Property Price Forecasting": "flagship_price_model",
}

for friendly_name, registry_name in models_to_check.items():
    prod_v = get_latest_model_version(registry_name, stage="Production")
    if not prod_v:
        # Check if we just trained but didn't register (e.g. initial run)
        st.info(
            f"**{friendly_name}**: Running from local artifact fallback (Not yet registered in MLflow)"
        )
    else:
        rc1, rc2, rc3 = st.columns([3, 1, 1])
        with rc1:
            st.success(f"**{friendly_name}**: Serving v{prod_v} from MLflow Production Registry")
        with rc2:
            if st.button(f"🔄 Rollback v{prod_v}", key=f"rb_{registry_name}"):
                with st.spinner("Rolling back..."):
                    success = rollback_model(registry_name)
                    if success:
                        st.success("Rollback successful! Refreshing...")
                        st.rerun()
                    else:
                        st.error("Rollback failed. No archived version found.")

st.divider()

# ─── Inference Volume & Confidence ──────────────────────────────────────────

st.markdown("### 📈 Inference Monitoring")

if not logs_df.empty:
    tab1, tab2 = st.tabs(["Volume Over Time", "Prediction Confidence"])

    with tab1:
        vol = (
            logs_df.groupby([pd.Grouper(key="timestamp", freq="H"), "model_name"])
            .size()
            .reset_index(name="count")
        )
        fig = px.line(
            vol, x="timestamp", y="count", color="model_name", title="Inference Volume (Hourly)"
        )
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        conf_df = logs_df.dropna(subset=["confidence"])
        if not conf_df.empty:
            fig2 = px.histogram(
                conf_df,
                x="confidence",
                color="model_name",
                barmode="overlay",
                title="Confidence Distribution",
                nbins=20,
            )
            fig2.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No confidence scores logged yet (regression models don't log confidence).")
else:
    st.info("No inferences logged yet. Visit the ML Intelligence page and run a prediction.")

st.divider()

# ─── Drift Reports ──────────────────────────────────────────────────────────

st.markdown("### 🌊 Evidently AI Drift Reports")

if drift:
    selected_model = st.selectbox("Select Model", list(drift.keys()))

    # Check if HTML exists
    safe_name = selected_model.lower().replace(" ", "_").replace("[", "").replace("]", "")
    html_path = DRIFT_DIR / f"{safe_name}_drift_report.html"

    if html_path.exists():
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        import streamlit.components.v1 as components

        components.html(html_content, height=800, scrolling=True)
    else:
        st.warning("Drift report HTML not found. Run the retrain pipeline first.")
else:
    st.info(
        "No drift reports available. This usually requires at least 5 inferences before a report can be generated."
    )
