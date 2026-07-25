"""
Page 10 — Scenario Simulator
Interactive What-If analysis for interest rates, marketing spend, and tier migration.
"""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import fmt_money, fmt_pct, fmt_num
from src.config.filters import render_global_sidebar, apply_global_filters
from src.utils.data_loader import load_full_dataset, load_kpis


def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

df = load_full_dataset()
kpis = load_kpis()
df = apply_global_filters(df)
render_global_sidebar(df)

st.markdown(
    """
<div class="page-header">
  <h1>🎮 Scenario Simulator</h1>
  <p class="subtitle">What-If Analysis · Revenue Forecasting · Stress Testing</p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown("### 🎛️ Simulation Parameters")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### Macro Environment")
    rate_shock = st.slider(
        "Interest Rate Shock (bps)", min_value=-200, max_value=400, value=0, step=25
    )
    market_growth = st.slider(
        "Base Market Growth (%)", min_value=-10.0, max_value=20.0, value=2.0, step=0.5
    )

with col2:
    st.markdown("#### Strategic Levers")
    marketing_uplift = st.slider(
        "Marketing Spend Uplift (%)", min_value=0.0, max_value=100.0, value=0.0, step=5.0
    )
    loyalty_prog = st.checkbox("Enable Platinum Loyalty Tier", value=False)

with col3:
    st.markdown("#### Model Calibrations")
    conversion_elasticity = st.slider(
        "Conversion Elasticity", min_value=0.5, max_value=2.0, value=1.0, step=0.1
    )

st.divider()

# Compute simulation
base_revenue = (
    df["avg_price"].sum()
    if not df.empty and "avg_price" in df.columns
    else kpis.get("total_revenue", 0)
)
base_buyers = len(df) if not df.empty else kpis.get("total_customers", 0)
loan_buyers = (
    df["loan_flag"].sum()
    if not df.empty and "loan_flag" in df.columns
    else int(base_buyers * kpis.get("loan_rate", 0))
)

# 1 bps = 0.01%
# Assume +100 bps rate shock drops loan buyer conversion by 5% * elasticity
rate_impact = -(rate_shock / 100.0) * 0.05 * conversion_elasticity
sim_loan_buyers = max(0, int(loan_buyers * (1 + rate_impact)))
buyer_delta = sim_loan_buyers - loan_buyers

# Marketing uplift: +10% spend = +2% base buyers
mkt_impact = (marketing_uplift / 10.0) * 0.02
sim_base_buyers = int(base_buyers * (1 + mkt_impact + (market_growth / 100.0)))
total_sim_buyers = sim_base_buyers + buyer_delta

# Platinum loyalty: increases avg price by 3%
loyalty_multiplier = 1.03 if loyalty_prog else 1.0
avg_price = kpis.get("avg_sale_price", base_revenue / max(base_buyers, 1))

sim_revenue = total_sim_buyers * avg_price * loyalty_multiplier

st.markdown("### 📊 Simulation Results")

rev_delta = sim_revenue - base_revenue
rev_pct = (rev_delta / max(base_revenue, 1)) * 100

buyer_delta_total = total_sim_buyers - base_buyers
buyer_pct = (buyer_delta_total / max(base_buyers, 1)) * 100

c1, c2, c3, c4 = st.columns(4)

c1.metric("Projected Revenue", fmt_money(sim_revenue), f"{rev_pct:+.1f}%")
c2.metric("Projected Buyers", fmt_num(total_sim_buyers), f"{buyer_pct:+.1f}%")
c3.metric("Lost Loan Conversions", fmt_num(min(0, buyer_delta)), f"due to {rate_shock:+} bps")
c4.metric(
    "Avg Sale Price", fmt_money(avg_price * loyalty_multiplier), "+3.0%" if loyalty_prog else "0.0%"
)

st.divider()

st.markdown("### 📈 Revenue Trajectory")

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
base_monthly = [base_revenue / 12] * 12
sim_monthly = [sim_revenue / 12] * 12

# Add some seasonality curve
seasonality = [0.8, 0.9, 1.1, 1.2, 1.3, 1.1, 1.0, 0.9, 0.95, 1.0, 1.1, 1.2]
base_trend = [b * s for b, s in zip(base_monthly, seasonality)]
sim_trend = [b * s for b, s in zip(sim_monthly, seasonality)]

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=months,
        y=base_trend,
        name="Base Forecast",
        line=dict(color="#8B949E", width=2, dash="dash"),
        fill="tozeroy",
        fillcolor="rgba(139,148,158,0.1)",
    )
)
fig.add_trace(
    go.Scatter(
        x=months,
        y=sim_trend,
        name="Simulated Scenario",
        line=dict(color="#58A6FF", width=3),
        fill="tonexty",
        fillcolor="rgba(88,166,255,0.2)",
    )
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    yaxis_title="Monthly Revenue ($)",
    hovermode="x unified",
    margin=dict(l=20, r=20, t=20, b=20),
)
st.plotly_chart(fig, use_container_width=True)
