"""
Page 1 — Executive Command Center
Top-level KPI dashboard with revenue, segment overview, and AI insights.
"""

import sys
from pathlib import Path

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import (
    SEGMENT_COLORS,
    fmt_money,
    fmt_pct,
    fmt_num,
    P_METADATA,
    P_CLUSTERING,
)
from src.config.filters import render_global_sidebar, apply_global_filters
from src.utils.data_loader import (
    load_kpis,
    load_segment_summary,
    load_cluster_metrics,
    load_model_a_metrics,
    load_model_b_metrics,
    load_model_c_metrics,
    load_drift_summary,
    load_executive_insights,
    load_executive_story,
    load_full_dataset,
    df_to_csv_bytes,
)
from components.kpi_cards import kpi_card, metric_row, insight_card
from components.charts import (
    segment_donut,
    segment_revenue_bar,
    segment_heatmap,
    radar_chart,
    loan_vs_investment_bubble,
)


# ── CSS inject ───────────────────────────────────────────────────────────────
def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

# ── Page header ──────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="page-header">
  <h1>🏛️ Executive Command Center</h1>
  <p class="subtitle">Real-time portfolio KPIs &nbsp;·&nbsp; Segment intelligence &nbsp;·&nbsp; AI-generated insights</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Load data ────────────────────────────────────────────────────────────────
kpis = load_kpis()
seg = load_segment_summary()
clust_m = load_cluster_metrics()
insights = load_executive_insights()
story = load_executive_story()
df = load_full_dataset()
df = apply_global_filters(df)
render_global_sidebar(df)
heatmap_df = None
radar_df = None
try:
    from src.utils.data_loader import load_cluster_heatmap, load_cluster_radar

    heatmap_df = load_cluster_heatmap()
    radar_df = load_cluster_radar()
except Exception:
    pass

if st.checkbox("🔍 Debug: Show column names"):
    st.write("Radar DF columns:", radar_df.columns.tolist() if radar_df is not None else "None")
    st.write(
        "Heatmap DF columns:", heatmap_df.columns.tolist() if heatmap_df is not None else "None"
    )
    st.write("Segment summary columns:", seg.columns.tolist() if seg is not None else "None")

# ── Tier-1 KPI Row ───────────────────────────────────────────────────────────
st.markdown("### 📊 Portfolio Overview")
metric_row(
    [
        {
            "label": "Total Portfolio Value",
            "value": fmt_money(kpis["total_revenue"]),
            "icon": "💰",
            "color": "#2D6A4F",
        },
        {
            "label": "Active Buyers",
            "value": fmt_num(kpis["total_customers"]),
            "icon": "👥",
            "color": "#58A6FF",
        },
        {
            "label": "Avg Transaction Price",
            "value": fmt_money(kpis["avg_sale_price"]),
            "icon": "🏠",
            "color": "#F4A261",
        },
        {
            "label": "Avg Property Size (sqft)",
            "value": fmt_num(kpis["avg_property_size"], 0),
            "icon": "📐",
            "color": "#457B9D",
        },
    ]
)

st.markdown("&nbsp;", unsafe_allow_html=True)
metric_row(
    [
        {
            "label": "Investment Rate",
            "value": fmt_pct(kpis["investment_rate"]),
            "icon": "📈",
            "color": "#E63946",
        },
        {
            "label": "Loan Penetration",
            "value": fmt_pct(kpis["loan_rate"]),
            "icon": "🏦",
            "color": "#D29922",
        },
        {
            "label": "Corporate Buyers",
            "value": fmt_pct(kpis["corporate_rate"]),
            "icon": "🏢",
            "color": "#A8DADC",
        },
        {
            "label": "Market Countries",
            "value": str(kpis["countries"]),
            "icon": "🌍",
            "color": "#6A0572",
        },
    ]
)

st.divider()

# ── Segment charts ────────────────────────────────────────────────────────────
st.markdown("### 🎯 Segment Intelligence")
col1, col2 = st.columns([1, 1])

with col1:
    fig_donut = segment_donut(seg)
    st.plotly_chart(fig_donut, use_container_width=True)

with col2:
    fig_rev = segment_revenue_bar(seg)
    st.plotly_chart(fig_rev, use_container_width=True)

# Segment KPI table
st.markdown("#### Segment Performance Table")
seg_display = seg[
    [
        "segment_name",
        "count",
        "total_revenue",
        "avg_price",
        "avg_age",
        "loan_pct",
        "invest_pct",
        "avg_inv_score",
    ]
].copy()
seg_display.columns = [
    "Segment",
    "Buyers",
    "Revenue ($)",
    "Avg Price ($)",
    "Avg Age",
    "Loan Rate (%)",
    "Invest Rate (%)",
    "Avg Score",
]
for col in ["Revenue ($)", "Avg Price ($)"]:
    seg_display[col] = seg_display[col].apply(lambda v: f"${v:,.0f}")
for col in ["Loan Rate (%)", "Invest Rate (%)", "Avg Score"]:
    seg_display[col] = seg_display[col].apply(lambda v: f"{v:.1f}")
seg_display["Avg Age"] = seg_display["Avg Age"].apply(lambda v: f"{v:.1f}")
st.dataframe(seg_display, use_container_width=True, hide_index=True)

st.divider()

# ── Radar + Heatmap ──────────────────────────────────────────────────────────
if radar_df is not None and heatmap_df is not None:
    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(radar_chart(radar_df), use_container_width=True)
    with col4:
        st.plotly_chart(segment_heatmap(heatmap_df), use_container_width=True)

st.divider()

# ── Bubble chart: Loan vs Investment ─────────────────────────────────────────
st.markdown("### 📌 Strategic Quadrant — Loan vs Investment Behaviour")
st.plotly_chart(loan_vs_investment_bubble(seg), use_container_width=True)

st.divider()

# ── Model & Cluster badges ────────────────────────────────────────────────────
st.markdown("### ⚙️ AI Platform Health")
c1, c2, c3, c4 = st.columns(4)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.models.registry import get_latest_model_version

ma = load_model_a_metrics()
mb = load_model_b_metrics()
mc = load_model_c_metrics()
drift_a = load_drift_summary("Property Price Forecasting")
drift_status = "Healthy" if not drift_a.get("dataset_drift") else "Drift Detected"

prod_v = get_latest_model_version("flagship_price_model", stage="Production")
ver_str = f"v{prod_v}" if prod_v else "Local Fallback"

with c1:
    st.metric("Model A (Price)", f"R² {ma.get('cv_r2_mean', 0):.4f}")
with c2:
    st.metric("Model C (Segment)", f"F1 {mc.get('cv_f1_weighted_mean', 0):.4f}")
with c3:
    st.metric("System Drift", drift_status)
with c4:
    st.metric("Registry Version", ver_str)

st.divider()

# ── Executive Story ───────────────────────────────────────────────────────────
st.markdown("### 📖 Executive Summary")
st.markdown(
    f"""<div class="story-block">
        <h3>Strategic Overview</h3>
        <p>{story.get('executive_summary', '')}</p>
    </div>""",
    unsafe_allow_html=True,
)

col5, col6 = st.columns(2)
with col5:
    st.markdown("#### 💡 Top Opportunities")
    for i, opp in enumerate(insights.get("top_opportunities", []), 1):
        insight_card("", opp, "opportunity", i)

with col6:
    st.markdown("#### ⚠️ Top Risks")
    for i, risk in enumerate(insights.get("top_risks", []), 1):
        insight_card("", risk, "risk", i)

st.divider()

# ── Download center ───────────────────────────────────────────────────────────
st.markdown("### ⬇️ Download Center")
dc1, dc2, dc3 = st.columns(3)
with dc1:
    st.download_button(
        "📥 Full Buyer Dataset (CSV)",
        data=df_to_csv_bytes(df),
        file_name="parcl_full_buyers.csv",
        mime="text/csv",
    )
with dc2:
    st.download_button(
        "📥 Segment Summary (CSV)",
        data=df_to_csv_bytes(seg),
        file_name="segment_summary.csv",
        mime="text/csv",
    )
with dc3:
    import json

    kpi_bytes = json.dumps(kpis, indent=2).encode("utf-8")
    st.download_button(
        "📥 KPI Report (JSON)",
        data=kpi_bytes,
        file_name="executive_kpis.json",
        mime="application/json",
    )


# """
# Page 1 — Executive Command Center
# Top-level KPI dashboard with revenue, segment overview, and AI insights.
# """

# import sys
# from pathlib import Path

# import streamlit as st
# import sys
# from pathlib import Path

# sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# from src.config.settings import (
#     SEGMENT_COLORS,
#     fmt_money,
#     fmt_pct,
#     fmt_num,
#     P_METADATA,
#     P_CLUSTERING,
# )
# from src.config.filters import render_global_sidebar, apply_global_filters
# from src.utils.data_loader import (
#     load_kpis,
#     load_segment_summary,
#     load_cluster_metrics,
#     load_model_a_metrics,
#     load_model_b_metrics,
#     load_model_c_metrics,
#     load_drift_summary,
#     load_executive_insights,
#     load_executive_story,
#     load_full_dataset,
#     df_to_csv_bytes,
# )
# from components.kpi_cards import kpi_card, metric_row, insight_card
# from components.charts import (
#     segment_donut,
#     segment_revenue_bar,
#     segment_heatmap,
#     radar_chart,
#     loan_vs_investment_bubble,
# )


# # ── CSS inject ───────────────────────────────────────────────────────────────
# def _css():
#     p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
#     if p.exists():
#         st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# _css()

# # ── Page header ──────────────────────────────────────────────────────────────
# st.markdown(
#     """
# <div class="page-header">
#   <h1>🏛️ Executive Command Center</h1>
#   <p class="subtitle">Real-time portfolio KPIs &nbsp;·&nbsp; Segment intelligence &nbsp;·&nbsp; AI-generated insights</p>
# </div>
# """,
#     unsafe_allow_html=True,
# )

# # ── Load data ────────────────────────────────────────────────────────────────
# kpis = load_kpis()
# seg = load_segment_summary()
# clust_m = load_cluster_metrics()
# insights = load_executive_insights()
# story = load_executive_story()
# df = load_full_dataset()
# df = apply_global_filters(df)
# render_global_sidebar(df)
# heatmap_df = None
# radar_df = None
# try:
#     from src.utils.data_loader import load_cluster_heatmap, load_cluster_radar

#     heatmap_df = load_cluster_heatmap()
#     radar_df = load_cluster_radar()
# except Exception:
#     pass

# # ── Tier-1 KPI Row ───────────────────────────────────────────────────────────
# st.markdown("### 📊 Portfolio Overview")
# metric_row(
#     [
#         {
#             "label": "Total Portfolio Value",
#             "value": fmt_money(kpis["total_revenue"]),
#             "icon": "💰",
#             "color": "#2D6A4F",
#         },
#         {
#             "label": "Active Buyers",
#             "value": fmt_num(kpis["total_customers"]),
#             "icon": "👥",
#             "color": "#58A6FF",
#         },
#         {
#             "label": "Avg Transaction Price",
#             "value": fmt_money(kpis["avg_sale_price"]),
#             "icon": "🏠",
#             "color": "#F4A261",
#         },
#         {
#             "label": "Avg Property Size (sqft)",
#             "value": fmt_num(kpis["avg_property_size"], 0),
#             "icon": "📐",
#             "color": "#457B9D",
#         },
#     ]
# )

# st.markdown("&nbsp;", unsafe_allow_html=True)
# metric_row(
#     [
#         {
#             "label": "Investment Rate",
#             "value": fmt_pct(kpis["investment_rate"]),
#             "icon": "📈",
#             "color": "#E63946",
#         },
#         {
#             "label": "Loan Penetration",
#             "value": fmt_pct(kpis["loan_rate"]),
#             "icon": "🏦",
#             "color": "#D29922",
#         },
#         {
#             "label": "Corporate Buyers",
#             "value": fmt_pct(kpis["corporate_rate"]),
#             "icon": "🏢",
#             "color": "#A8DADC",
#         },
#         {
#             "label": "Market Countries",
#             "value": str(kpis["countries"]),
#             "icon": "🌍",
#             "color": "#6A0572",
#         },
#     ]
# )

# st.divider()

# # ── Segment charts ────────────────────────────────────────────────────────────
# st.markdown("### 🎯 Segment Intelligence")
# col1, col2 = st.columns([1, 1])

# with col1:
#     fig_donut = segment_donut(seg)
#     st.plotly_chart(fig_donut, use_container_width=True)

# with col2:
#     fig_rev = segment_revenue_bar(seg)
#     st.plotly_chart(fig_rev, use_container_width=True)

# # Segment KPI table
# st.markdown("#### Segment Performance Table")
# seg_display = seg[
#     [
#         "segment_name",
#         "count",
#         "total_revenue",
#         "avg_price",
#         "avg_age",
#         "loan_pct",
#         "invest_pct",
#         "avg_inv_score",
#     ]
# ].copy()
# seg_display.columns = [
#     "Segment",
#     "Buyers",
#     "Revenue ($)",
#     "Avg Price ($)",
#     "Avg Age",
#     "Loan Rate (%)",
#     "Invest Rate (%)",
#     "Avg Score",
# ]
# for col in ["Revenue ($)", "Avg Price ($)"]:
#     seg_display[col] = seg_display[col].apply(lambda v: f"${v:,.0f}")
# for col in ["Loan Rate (%)", "Invest Rate (%)", "Avg Score"]:
#     seg_display[col] = seg_display[col].apply(lambda v: f"{v:.1f}")
# seg_display["Avg Age"] = seg_display["Avg Age"].apply(lambda v: f"{v:.1f}")
# st.dataframe(seg_display, use_container_width=True, hide_index=True)

# st.divider()

# # ── Radar + Heatmap ──────────────────────────────────────────────────────────
# if radar_df is not None and heatmap_df is not None:
#     col3, col4 = st.columns(2)
#     with col3:
#         st.plotly_chart(radar_chart(radar_df), use_container_width=True)
#     with col4:
#         st.plotly_chart(segment_heatmap(heatmap_df), use_container_width=True)

# st.divider()

# # ── Bubble chart: Loan vs Investment ─────────────────────────────────────────
# st.markdown("### 📌 Strategic Quadrant — Loan vs Investment Behaviour")
# st.plotly_chart(loan_vs_investment_bubble(seg), use_container_width=True)

# st.divider()

# # ── Model & Cluster badges ────────────────────────────────────────────────────
# st.markdown("### ⚙️ AI Platform Health")
# c1, c2, c3, c4 = st.columns(4)
# import sys
# from pathlib import Path

# sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
# from src.models.registry import get_latest_model_version

# ma = load_model_a_metrics()
# mb = load_model_b_metrics()
# mc = load_model_c_metrics()
# drift_a = load_drift_summary("Property Price Forecasting")
# drift_status = "Healthy" if not drift_a.get("dataset_drift") else "Drift Detected"

# prod_v = get_latest_model_version("flagship_price_model", stage="Production")
# ver_str = f"v{prod_v}" if prod_v else "Local Fallback"

# with c1:
#     st.metric("Model A (Price)", f"R² {ma.get('cv_r2_mean', 0):.4f}")
# with c2:
#     st.metric("Model C (Segment)", f"F1 {mc.get('cv_f1_weighted_mean', 0):.4f}")
# with c3:
#     st.metric("System Drift", drift_status)
# with c4:
#     st.metric("Registry Version", ver_str)

# st.divider()

# # ── Executive Story ───────────────────────────────────────────────────────────
# st.markdown("### 📖 Executive Summary")
# st.markdown(
#     f"""<div class="story-block">
#         <h3>Strategic Overview</h3>
#         <p>{story.get('executive_summary', '')}</p>
#     </div>""",
#     unsafe_allow_html=True,
# )

# col5, col6 = st.columns(2)
# with col5:
#     st.markdown("#### 💡 Top Opportunities")
#     for i, opp in enumerate(insights.get("top_opportunities", []), 1):
#         insight_card("", opp, "opportunity", i)

# with col6:
#     st.markdown("#### ⚠️ Top Risks")
#     for i, risk in enumerate(insights.get("top_risks", []), 1):
#         insight_card("", risk, "risk", i)

# st.divider()

# # ── Download center ───────────────────────────────────────────────────────────
# st.markdown("### ⬇️ Download Center")
# dc1, dc2, dc3 = st.columns(3)
# with dc1:
#     st.download_button(
#         "📥 Full Buyer Dataset (CSV)",
#         data=df_to_csv_bytes(df),
#         file_name="parcl_full_buyers.csv",
#         mime="text/csv",
#     )
# with dc2:
#     st.download_button(
#         "📥 Segment Summary (CSV)",
#         data=df_to_csv_bytes(seg),
#         file_name="segment_summary.csv",
#         mime="text/csv",
#     )
# with dc3:
#     import json

#     kpi_bytes = json.dumps(kpis, indent=2).encode("utf-8")
#     st.download_button(
#         "📥 KPI Report (JSON)",
#         data=kpi_bytes,
#         file_name="executive_kpis.json",
#         mime="application/json",
#     )
