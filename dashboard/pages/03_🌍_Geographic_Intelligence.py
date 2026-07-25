"""
Page 3 — Geographic Intelligence
Country-level market analysis, choropleth, revenue distribution, segment composition.
"""

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import SEGMENT_COLORS, fmt_money, fmt_num, P_GEO
from src.config.filters import render_global_sidebar, apply_global_filters
from src.utils.data_loader import (
    load_country_summary,
    load_country_revenue,
    load_country_segments,
    load_geo_dashboard,
    load_geo_pivot,
    load_html,
    df_to_csv_bytes,
)
from components.charts import country_choropleth, country_bar, country_segment_stacked


def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

st.markdown(
    """
<div class="page-header">
  <h1>🌍 Geographic Intelligence</h1>
  <p class="subtitle">10-country market analysis &nbsp;·&nbsp; Revenue maps &nbsp;·&nbsp; Segment composition by region</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Load ─────────────────────────────────────────────────────────────────────
country_df = load_country_summary()
rev_df = load_country_revenue()
cs_df = load_country_segments()
geo_df = load_geo_dashboard()
pivot_df = load_geo_pivot()

if st.checkbox("🔍 Debug: Show column names"):
    st.write("Country Segments DF columns:", cs_df.columns.tolist())
    st.write("Country summary columns:", country_df.columns.tolist())

# ── Sidebar filter ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Filters")
    color_metric = st.selectbox(
        "Choropleth metric",
        ["buyer_count", "total_revenue", "avg_inv_score", "avg_price", "invest_pct"],
        format_func=lambda x: x.replace("_", " ").title(),
    )
    selected_countries = st.multiselect(
        "Highlight countries",
        options=sorted(country_df["country"].unique()),
        default=[],
    )

# ── Country KPI strip ───────────────────────────────────────────────────────────
st.markdown("### 🌐 Market Overview")
top_country = country_df.loc[country_df["buyer_count"].idxmax()]
top_rev_ctry = country_df.loc[country_df["total_revenue"].idxmax()]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Markets Covered", str(len(country_df)))
c2.metric("Largest Market", top_country["country"], f"{int(top_country['buyer_count'])} buyers")
c3.metric("Highest Revenue", top_rev_ctry["country"], fmt_money(top_rev_ctry["total_revenue"]))
c4.metric(
    "Highest Avg Score",
    country_df.loc[country_df["avg_inv_score"].idxmax(), "country"],
    f"{country_df['avg_inv_score'].max():.1f} / 100",
)

st.divider()

# ── Choropleth ───────────────────────────────────────────────────────────────────
st.markdown("### 🗺️ Global Choropleth Map")
fig_map = country_choropleth(
    country_df,
    color_col=color_metric,
    title=f"Global Distribution — {color_metric.replace('_',' ').title()}",
)
st.plotly_chart(fig_map, use_container_width=True)

# Interactive HTML embed fallback
with st.expander("🌐 Full Interactive Map (pre-rendered)"):
    html_content = load_html(P_GEO / "geo_distribution.html")
    st.components.v1.html(html_content, height=520, scrolling=False)

st.divider()

# ── Revenue + buyer bars ──────────────────────────────────────────────────────────
st.markdown("### 📊 Country Performance")
col5, col6 = st.columns(2)
with col5:
    st.plotly_chart(
        country_bar(country_df, "buyer_count", "Buyer Count by Country"),
        use_container_width=True,
    )
with col6:
    st.plotly_chart(
        country_bar(rev_df, "total_revenue", "Total Revenue by Country ($)"),
        use_container_width=True,
    )

col7, col8 = st.columns(2)
with col7:
    st.plotly_chart(
        country_bar(country_df, "avg_inv_score", "Avg Investment Score by Country"),
        use_container_width=True,
    )
with col8:
    st.plotly_chart(
        country_bar(country_df, "invest_pct", "Investment Rate % by Country"),
        use_container_width=True,
    )

st.divider()

# ── Segment composition ──────────────────────────────────────────────────────────
st.markdown("### 🎯 Segment Composition by Country")
st.plotly_chart(country_segment_stacked(cs_df), use_container_width=True)

# ── Data table ────────────────────────────────────────────────────────────────────
st.markdown("### 📎 Country Detail Table")
display = country_df.copy()
for col in ["avg_price", "total_revenue"]:
    display[col] = display[col].apply(lambda v: f"${v:,.0f}")
for col in ["avg_inv_score", "avg_satisfaction"]:
    display[col] = display[col].apply(lambda v: f"{v:.1f}")
for col in ["invest_pct", "loan_rate"]:
    display[col] = display[col].apply(lambda v: f"{v:.1f}%")
st.dataframe(display, use_container_width=True, hide_index=True)

st.download_button(
    "⬇️ Download Country Summary",
    data=df_to_csv_bytes(country_df),
    file_name="country_summary.csv",
    mime="text/csv",
)



# """
# Page 3 — Geographic Intelligence
# Country-level market analysis, choropleth, revenue distribution, segment composition.
# """

# import sys
# from pathlib import Path

# import plotly.graph_objects as go
# import streamlit as st
# import sys
# from pathlib import Path

# sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# from src.config.settings import SEGMENT_COLORS, fmt_money, fmt_num, P_GEO
# from src.config.filters import render_global_sidebar, apply_global_filters
# from src.utils.data_loader import (
#     load_country_summary,
#     load_country_revenue,
#     load_country_segments,
#     load_geo_dashboard,
#     load_geo_pivot,
#     load_html,
#     df_to_csv_bytes,
# )
# from components.charts import country_choropleth, country_bar, country_segment_stacked


# def _css():
#     p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
#     if p.exists():
#         st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# _css()

# st.markdown(
#     """
# <div class="page-header">
#   <h1>🌍 Geographic Intelligence</h1>
#   <p class="subtitle">10-country market analysis &nbsp;·&nbsp; Revenue maps &nbsp;·&nbsp; Segment composition by region</p>
# </div>
# """,
#     unsafe_allow_html=True,
# )

# # ── Load ─────────────────────────────────────────────────────────────────────
# country_df = load_country_summary()
# rev_df = load_country_revenue()
# cs_df = load_country_segments()
# geo_df = load_geo_dashboard()
# pivot_df = load_geo_pivot()

# # ── Sidebar filter ────────────────────────────────────────────────────────────
# with st.sidebar:
#     st.markdown("### 🎛️ Filters")
#     color_metric = st.selectbox(
#         "Choropleth metric",
#         ["buyer_count", "total_revenue", "avg_inv_score", "avg_price", "invest_pct"],
#         format_func=lambda x: x.replace("_", " ").title(),
#     )
#     selected_countries = st.multiselect(
#         "Highlight countries",
#         options=sorted(country_df["country"].unique()),
#         default=[],
#     )

# # ── Country KPI strip ───────────────────────────────────────────────────────────
# st.markdown("### 🌐 Market Overview")
# top_country = country_df.loc[country_df["buyer_count"].idxmax()]
# top_rev_ctry = country_df.loc[country_df["total_revenue"].idxmax()]
# c1, c2, c3, c4 = st.columns(4)
# c1.metric("Markets Covered", str(len(country_df)))
# c2.metric("Largest Market", top_country["country"], f"{int(top_country['buyer_count'])} buyers")
# c3.metric("Highest Revenue", top_rev_ctry["country"], fmt_money(top_rev_ctry["total_revenue"]))
# c4.metric(
#     "Highest Avg Score",
#     country_df.loc[country_df["avg_inv_score"].idxmax(), "country"],
#     f"{country_df['avg_inv_score'].max():.1f} / 100",
# )

# st.divider()

# # ── Choropleth ───────────────────────────────────────────────────────────────────
# st.markdown("### 🗺️ Global Choropleth Map")
# fig_map = country_choropleth(
#     country_df,
#     color_col=color_metric,
#     title=f"Global Distribution — {color_metric.replace('_',' ').title()}",
# )
# st.plotly_chart(fig_map, use_container_width=True)

# # Interactive HTML embed fallback
# with st.expander("🌐 Full Interactive Map (pre-rendered)"):
#     html_content = load_html(P_GEO / "geo_distribution.html")
#     st.components.v1.html(html_content, height=520, scrolling=False)

# st.divider()

# # ── Revenue + buyer bars ──────────────────────────────────────────────────────────
# st.markdown("### 📊 Country Performance")
# col5, col6 = st.columns(2)
# with col5:
#     st.plotly_chart(
#         country_bar(country_df, "buyer_count", "Buyer Count by Country"),
#         use_container_width=True,
#     )
# with col6:
#     st.plotly_chart(
#         country_bar(rev_df, "total_revenue", "Total Revenue by Country ($)"),
#         use_container_width=True,
#     )

# col7, col8 = st.columns(2)
# with col7:
#     st.plotly_chart(
#         country_bar(country_df, "avg_inv_score", "Avg Investment Score by Country"),
#         use_container_width=True,
#     )
# with col8:
#     st.plotly_chart(
#         country_bar(country_df, "invest_pct", "Investment Rate % by Country"),
#         use_container_width=True,
#     )

# st.divider()

# # ── Segment composition ──────────────────────────────────────────────────────────
# st.markdown("### 🎯 Segment Composition by Country")
# st.plotly_chart(country_segment_stacked(cs_df), use_container_width=True)

# # ── Data table ────────────────────────────────────────────────────────────────────
# st.markdown("### 📎 Country Detail Table")
# display = country_df.copy()
# for col in ["avg_price", "total_revenue"]:
#     display[col] = display[col].apply(lambda v: f"${v:,.0f}")
# for col in ["avg_inv_score", "avg_satisfaction"]:
#     display[col] = display[col].apply(lambda v: f"{v:.1f}")
# for col in ["invest_pct", "loan_rate"]:
#     display[col] = display[col].apply(lambda v: f"{v:.1f}%")
# st.dataframe(display, use_container_width=True, hide_index=True)

# st.download_button(
#     "⬇️ Download Country Summary",
#     data=df_to_csv_bytes(country_df),
#     file_name="country_summary.csv",
#     mime="text/csv",
# )
