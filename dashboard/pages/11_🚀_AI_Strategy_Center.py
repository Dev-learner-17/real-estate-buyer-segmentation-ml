"""
Page 11 — AI Strategy Center
Aggregates alerts, risks, and strategic growth paths into an executive roadmap.
"""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import fmt_money
from src.config.filters import render_global_sidebar
from src.utils.data_loader import load_executive_insights, load_kpis, load_model_a_metrics
from src.utils.alerts import generate_executive_alerts, compute_portfolio_risk_index


def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

render_global_sidebar()

st.markdown(
    """
<div class="page-header">
  <h1>🚀 AI Strategy Center</h1>
  <p class="subtitle">Actionable Intelligence · Risk Register · Strategic Roadmap</p>
</div>
""",
    unsafe_allow_html=True,
)

insights = load_executive_insights()
kpis = load_kpis()
model_m = load_model_a_metrics()

# Generate live alerts (mocking df and cluster_metrics for now as we don't need heavy computation here)
dummy_df = pd.DataFrame(columns=["country", "loan_flag", "investment_tier"])
dummy_cluster = {"silhouette": 0.12}  # Force a medium alert
alerts = generate_executive_alerts(dummy_df, kpis, model_m, dummy_cluster)
risk_index = compute_portfolio_risk_index(alerts)

# ── Health Overview ───────────────────────────────────────────────────────────
st.markdown("### 🩺 Platform Health Overview")

c1, c2, c3 = st.columns(3)
with c1:
    color = "#2EA043" if risk_index < 4 else "#D29922" if risk_index < 7 else "#F85149"
    st.markdown(
        f"""
    <div class="gauge-wrap" style="border-top: 4px solid {color}">
        <div class="gauge-value">{risk_index:.1f}/10</div>
        <div class="gauge-label">Portfolio Risk Index</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        f"""
    <div class="gauge-wrap" style="border-top: 4px solid #58A6FF">
        <div class="gauge-value">{len([a for a in alerts if a['severity'] in ('CRITICAL', 'HIGH')])}</div>
        <div class="gauge-label">Active High/Critical Alerts</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        f"""
    <div class="gauge-wrap" style="border-top: 4px solid #8957E5">
        <div class="gauge-value">{len(insights.get("top_opportunities", []))}</div>
        <div class="gauge-label">Strategic Growth Opportunities</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

st.divider()

# ── Alert Register ────────────────────────────────────────────────────────────
st.markdown("### 🚨 Executive Alert Register")
if not alerts:
    st.success("No active alerts at this time. Portfolio health is nominal.")
else:
    for alert in alerts:
        cls_map = {
            "CRITICAL": "alert-critical",
            "HIGH": "alert-high",
            "MEDIUM": "alert-medium",
            "LOW": "alert-low",
        }
        st.markdown(
            f"""
        <div class="alert-card {cls_map.get(alert['severity'], 'alert-low')}">
            <div class="alert-icon">{alert['icon']}</div>
            <div class="alert-content">
                <div class="alert-title">{alert['severity']} · {alert['category']}</div>
                <div class="alert-message">{alert['message']}</div>
                <div class="alert-action">Recommended Action: {alert['action']}</div>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

st.divider()

# ── Strategic Roadmap ─────────────────────────────────────────────────────────
st.markdown("### 🗺️ AI Implementation Roadmap")

st.markdown(
    """
<div class="roadmap-phase" style="border-left-color: #58A6FF">
    <h4 style="margin:0 0 10px 0; color:#58A6FF">Phase 1: Immediate Remediation (0-30 Days)</h4>
    <ul style="color:var(--text-primary); margin-bottom:0; font-size:0.9rem">
        <li>Retrain XGBoost intent model incorporating latest 3-month transaction data.</li>
        <li>Implement automated data drift monitoring for feature inputs.</li>
        <li>Deploy fixed-rate partner programme to hedge First-Time Buyer interest rate exposure.</li>
    </ul>
</div>

<div class="roadmap-phase" style="border-left-color: #D29922">
    <h4 style="margin:0 0 10px 0; color:#D29922">Phase 2: Growth Execution (30-90 Days)</h4>
    <ul style="color:var(--text-primary); margin-bottom:0; font-size:0.9rem">
        <li>Launch Platinum loyalty tier targeting Gold segments with score > 65.</li>
        <li>Expand marketing acquisition in high-ROI, under-penetrated markets (e.g. Belgium).</li>
        <li>Integrate Web Analytics / CRM behavioral signals into ML pipelines.</li>
    </ul>
</div>

<div class="roadmap-phase" style="border-left-color: #2EA043">
    <h4 style="margin:0 0 10px 0; color:#2EA043">Phase 3: Strategic Transformation (90+ Days)</h4>
    <ul style="color:var(--text-primary); margin-bottom:0; font-size:0.9rem">
        <li>Deploy Next-Best-Action (NBA) recommendation engine to sales agents.</li>
        <li>Establish real-time API scoring for lead prioritization.</li>
        <li>Geographic diversification to cap single-market dependency to < 50%.</li>
    </ul>
</div>
""",
    unsafe_allow_html=True,
)
