"""
Page 2 — Buyer Segmentation Intelligence
Deep-dive into the 4 ML-derived buyer archetypes.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import SEGMENT_COLORS, fmt_money, fmt_pct, fmt_num
from src.config.filters import render_global_sidebar, apply_global_filters
from src.utils.data_loader import (
    load_full_dataset,
    load_segment_summary,
    load_cluster_centroids,
    load_cluster_radar,
    load_cluster_heatmap,
    load_cluster_feature_importance,
    load_age_distribution,
    load_price_distribution,
    load_area_distribution,
    load_rfm_distribution,
    df_to_csv_bytes,
)
from components.charts import (
    segment_donut,
    segment_heatmap,
    radar_chart,
    rfm_segment_bar,
    distribution_bar,
    scatter_matrix,
    investment_tier_bar,
)
from components.kpi_cards import insight_card, segment_badge


def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

st.markdown(
    """
<div class="page-header">
  <h1>🎯 Buyer Segmentation Intelligence</h1>
  <p class="subtitle">K-Means · GMM · Hierarchical clustering &nbsp;·&nbsp; 4 behavioural archetypes &nbsp;·&nbsp; Statistical validation</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Load ─────────────────────────────────────────────────────────────────────
df = load_full_dataset()
df = apply_global_filters(df)
render_global_sidebar(df)
seg = load_segment_summary()
centroids = load_cluster_centroids()
radar_df = load_cluster_radar()
heatmap_df = load_cluster_heatmap()
fi_df = load_cluster_feature_importance()
age_df = load_age_distribution()
price_df = load_price_distribution()
area_df = load_area_distribution()
rfm_df = load_rfm_distribution()

if st.checkbox("🔍 Debug: Show column names"):
    st.write("Radar DF columns:", radar_df.columns.tolist())
    st.write("Heatmap DF columns:", heatmap_df.columns.tolist())
    st.write("Segment summary columns:", seg.columns.tolist())
    st.write("Cluster centroids columns:", centroids.columns.tolist())

# ── Sidebar filter ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Filters")
    seg_filter = st.multiselect(
        "Segments",
        options=list(SEGMENT_COLORS.keys()),
        default=list(SEGMENT_COLORS.keys()),
    )
    country_filter = st.multiselect(
        "Countries",
        options=sorted(df["country"].unique()) if "country" in df.columns else [],
        default=[],
        placeholder="All countries",
    )
    tier_filter = st.multiselect(
        "Investment Tier",
        options=["Bronze", "Silver", "Gold", "Platinum"],
        default=[],
        placeholder="All tiers",
    )

# ── Apply filters ─────────────────────────────────────────────────────────────
df_f = df.copy()
if seg_filter:
    df_f = df_f[df_f["segment_name"].isin(seg_filter)]
if country_filter:
    df_f = df_f[df_f["country"].isin(country_filter)]
if tier_filter and "investment_tier" in df_f.columns:
    df_f = df_f[df_f["investment_tier"].isin(tier_filter)]

st.caption(f"Showing **{len(df_f):,}** of {len(df):,} buyers after filters.")

# ── Overview row ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Profiles", "🧩 Feature Deep-Dive", "📐 Distributions", "🔍 Explorer"]
)

# ── Tab 1: Profiles ───────────────────────────────────────────────────────────
with tab1:
    col1, col2 = st.columns([1, 1])
    with col1:
        fig_donut = segment_donut(
            df_f.groupby("segment_name").size().reset_index(name="count")
            if len(df_f) < len(df)
            else seg
        )
        st.plotly_chart(fig_donut, use_container_width=True)
    with col2:
        st.plotly_chart(radar_chart(radar_df), use_container_width=True)

    st.plotly_chart(segment_heatmap(heatmap_df), use_container_width=True)

    # Segment card grid
    st.markdown("#### Segment Archetypes")
    personas = {
        "Global Investors": {
            "icon": "🌐",
            "desc": "Mid-to-late career cash buyers with high investment intent and strong financial capacity. Largest revenue segment.",
            "badge": "badge-green",
        },
        "First-Time Buyers": {
            "icon": "🏡",
            "desc": "Younger buyers entering market with 100% loan dependency. Price-sensitive, relationship-driven.",
            "badge": "badge-blue",
        },
        "Corporate Buyers": {
            "icon": "🏢",
            "desc": "Company entities with highest RFM scores. Repeat transactors with bulk acquisition patterns.",
            "badge": "badge-red",
        },
        "Luxury Investors": {
            "icon": "💎",
            "desc": "HNW individuals targeting premium properties. Highest avg price and investment tier concentration.",
            "badge": "badge-gold",
        },
    }
    cols = st.columns(4)
    for col, (seg_name, info) in zip(cols, personas.items()):
        if seg_name not in seg_filter:
            continue
        color = SEGMENT_COLORS.get(seg_name, "#888")
        count_row = seg[seg["segment_name"] == seg_name]
        n = int(count_row["count"].iloc[0]) if not count_row.empty else 0
        rev = float(count_row["total_revenue"].iloc[0]) if not count_row.empty else 0
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-left:3px solid {color}">
                  <div style="font-size:1.5rem">{info['icon']}</div>
                  <div class="kpi-label">{seg_name}</div>
                  <div class="kpi-value" style="font-size:1.1rem">{n:,} buyers</div>
                  <div style="font-size:0.8rem;color:#8B949E;margin:4px 0">{fmt_money(rev)}</div>
                  <div style="font-size:0.78rem;color:#C9D1D9;margin-top:8px">{info['desc']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ── Tab 2: Feature Deep-Dive ─────────────────────────────────────────────────
with tab2:
    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(investment_tier_bar(df_f), use_container_width=True)
    with col4:
        st.plotly_chart(rfm_segment_bar(df_f), use_container_width=True)

    st.markdown("#### Cluster Feature Importance (Between-Cluster Variance)")
    if not fi_df.empty:
        fi_top = fi_df.head(9).sort_values("importance_pct", ascending=True)
        import plotly.graph_objects as go

        fig_fi = go.Figure(
            go.Bar(
                y=fi_top["feature"],
                x=fi_top["importance_pct"],
                orientation="h",
                marker=dict(color="#2D6A4F", line=dict(width=0)),
                text=[f"{v:.1f}%" for v in fi_top["importance_pct"]],
                textposition="outside",
            )
        )
        fig_fi.update_layout(
            template="plotly_dark",
            paper_bgcolor="#161B22",
            plot_bgcolor="#161B22",
            title="Clustering Feature Importance (%)",
            xaxis_title="% Variance Explained",
            margin=dict(l=20, r=20, t=40, b=20),
            font=dict(color="#E6EDF3"),
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("#### Cluster Centroids")
    st.dataframe(centroids, use_container_width=True, hide_index=True)

# ── Tab 3: Distributions ─────────────────────────────────────────────────────
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            distribution_bar(age_df, "age_group", "count", "Age Distribution", "#58A6FF"),
            use_container_width=True,
        )
        st.plotly_chart(
            distribution_bar(
                area_df, "area_bucket_sqft", "count", "Property Area Distribution (sqft)", "#F4A261"
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            distribution_bar(
                price_df, "price_bucket", "count", "Sale Price Distribution", "#2D6A4F"
            ),
            use_container_width=True,
        )
        st.plotly_chart(
            distribution_bar(rfm_df, "rfm_band", "count", "RFM Score Distribution", "#E63946"),
            use_container_width=True,
        )

# ── Tab 4: Explorer ───────────────────────────────────────────────────────────
with tab4:
    st.markdown("#### Interactive Buyer Explorer")
    num_cols = [
        c
        for c in [
            "avg_price",
            "avg_area",
            "investment_score",
            "satisfaction",
            "rfm_total",
            "recency_days",
            "age",
        ]
        if c in df_f.columns
    ]
    c5, c6, c7 = st.columns(3)
    x_ax = c5.selectbox("X-axis", num_cols, index=0)
    y_ax = c6.selectbox("Y-axis", num_cols, index=1 if len(num_cols) > 1 else 0)
    size_ = c7.selectbox("Bubble size", num_cols, index=2 if len(num_cols) > 2 else 0)

    import plotly.express as px

    sample = df_f.sample(min(800, len(df_f)), random_state=42)
    fig_sc = px.scatter(
        sample,
        x=x_ax,
        y=y_ax,
        size=size_,
        color="segment_name",
        color_discrete_map=SEGMENT_COLORS,
        hover_data=["client_id", "country", "investment_tier"],
        template="plotly_dark",
        opacity=0.7,
    )
    fig_sc.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font=dict(color="#E6EDF3"),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_sc, use_container_width=True)

    with st.expander("🔍 Raw data table (filtered)"):
        st.dataframe(df_f.head(200), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download filtered data",
            data=df_to_csv_bytes(df_f),
            file_name="filtered_buyers.csv",
            mime="text/csv",
        )



# """
# Page 2 — Buyer Segmentation Intelligence
# Deep-dive into the 4 ML-derived buyer archetypes.
# """

# import sys
# from pathlib import Path

# import pandas as pd
# import plotly.graph_objects as go
# import streamlit as st
# import sys
# from pathlib import Path

# sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# from src.config.settings import SEGMENT_COLORS, fmt_money, fmt_pct, fmt_num
# from src.config.filters import render_global_sidebar, apply_global_filters
# from src.utils.data_loader import (
#     load_full_dataset,
#     load_segment_summary,
#     load_cluster_centroids,
#     load_cluster_radar,
#     load_cluster_heatmap,
#     load_cluster_feature_importance,
#     load_age_distribution,
#     load_price_distribution,
#     load_area_distribution,
#     load_rfm_distribution,
#     df_to_csv_bytes,
# )
# from components.charts import (
#     segment_donut,
#     segment_heatmap,
#     radar_chart,
#     rfm_segment_bar,
#     distribution_bar,
#     scatter_matrix,
#     investment_tier_bar,
# )
# from components.kpi_cards import insight_card, segment_badge


# def _css():
#     p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
#     if p.exists():
#         st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# _css()

# st.markdown(
#     """
# <div class="page-header">
#   <h1>🎯 Buyer Segmentation Intelligence</h1>
#   <p class="subtitle">K-Means · GMM · Hierarchical clustering &nbsp;·&nbsp; 4 behavioural archetypes &nbsp;·&nbsp; Statistical validation</p>
# </div>
# """,
#     unsafe_allow_html=True,
# )

# # ── Load ─────────────────────────────────────────────────────────────────────
# df = load_full_dataset()
# df = apply_global_filters(df)
# render_global_sidebar(df)
# seg = load_segment_summary()
# centroids = load_cluster_centroids()
# radar_df = load_cluster_radar()
# heatmap_df = load_cluster_heatmap()
# fi_df = load_cluster_feature_importance()
# age_df = load_age_distribution()
# price_df = load_price_distribution()
# area_df = load_area_distribution()
# rfm_df = load_rfm_distribution()

# # ── Sidebar filter ────────────────────────────────────────────────────────────
# with st.sidebar:
#     st.markdown("### 🎛️ Filters")
#     seg_filter = st.multiselect(
#         "Segments",
#         options=list(SEGMENT_COLORS.keys()),
#         default=list(SEGMENT_COLORS.keys()),
#     )
#     country_filter = st.multiselect(
#         "Countries",
#         options=sorted(df["country"].unique()) if "country" in df.columns else [],
#         default=[],
#         placeholder="All countries",
#     )
#     tier_filter = st.multiselect(
#         "Investment Tier",
#         options=["Bronze", "Silver", "Gold", "Platinum"],
#         default=[],
#         placeholder="All tiers",
#     )

# # ── Apply filters ─────────────────────────────────────────────────────────────
# df_f = df.copy()
# if seg_filter:
#     df_f = df_f[df_f["segment_name"].isin(seg_filter)]
# if country_filter:
#     df_f = df_f[df_f["country"].isin(country_filter)]
# if tier_filter and "investment_tier" in df_f.columns:
#     df_f = df_f[df_f["investment_tier"].isin(tier_filter)]

# st.caption(f"Showing **{len(df_f):,}** of {len(df):,} buyers after filters.")

# # ── Overview row ─────────────────────────────────────────────────────────────
# tab1, tab2, tab3, tab4 = st.tabs(
#     ["📊 Profiles", "🧩 Feature Deep-Dive", "📐 Distributions", "🔍 Explorer"]
# )

# # ── Tab 1: Profiles ───────────────────────────────────────────────────────────
# with tab1:
#     col1, col2 = st.columns([1, 1])
#     with col1:
#         fig_donut = segment_donut(
#             df_f.groupby("segment_name").size().reset_index(name="count")
#             if len(df_f) < len(df)
#             else seg
#         )
#         st.plotly_chart(fig_donut, use_container_width=True)
#     with col2:
#         st.plotly_chart(radar_chart(radar_df), use_container_width=True)

#     st.plotly_chart(segment_heatmap(heatmap_df), use_container_width=True)

#     # Segment card grid
#     st.markdown("#### Segment Archetypes")
#     personas = {
#         "Global Investors": {
#             "icon": "🌐",
#             "desc": "Mid-to-late career cash buyers with high investment intent and strong financial capacity. Largest revenue segment.",
#             "badge": "badge-green",
#         },
#         "First-Time Buyers": {
#             "icon": "🏡",
#             "desc": "Younger buyers entering market with 100% loan dependency. Price-sensitive, relationship-driven.",
#             "badge": "badge-blue",
#         },
#         "Corporate Buyers": {
#             "icon": "🏢",
#             "desc": "Company entities with highest RFM scores. Repeat transactors with bulk acquisition patterns.",
#             "badge": "badge-red",
#         },
#         "Luxury Investors": {
#             "icon": "💎",
#             "desc": "HNW individuals targeting premium properties. Highest avg price and investment tier concentration.",
#             "badge": "badge-gold",
#         },
#     }
#     cols = st.columns(4)
#     for col, (seg_name, info) in zip(cols, personas.items()):
#         if seg_name not in seg_filter:
#             continue
#         color = SEGMENT_COLORS.get(seg_name, "#888")
#         count_row = seg[seg["segment_name"] == seg_name]
#         n = int(count_row["count"].iloc[0]) if not count_row.empty else 0
#         rev = float(count_row["total_revenue"].iloc[0]) if not count_row.empty else 0
#         with col:
#             st.markdown(
#                 f"""
#                 <div class="kpi-card" style="border-left:3px solid {color}">
#                   <div style="font-size:1.5rem">{info['icon']}</div>
#                   <div class="kpi-label">{seg_name}</div>
#                   <div class="kpi-value" style="font-size:1.1rem">{n:,} buyers</div>
#                   <div style="font-size:0.8rem;color:#8B949E;margin:4px 0">{fmt_money(rev)}</div>
#                   <div style="font-size:0.78rem;color:#C9D1D9;margin-top:8px">{info['desc']}</div>
#                 </div>
#                 """,
#                 unsafe_allow_html=True,
#             )

# # ── Tab 2: Feature Deep-Dive ─────────────────────────────────────────────────
# with tab2:
#     col3, col4 = st.columns(2)
#     with col3:
#         st.plotly_chart(investment_tier_bar(df_f), use_container_width=True)
#     with col4:
#         st.plotly_chart(rfm_segment_bar(df_f), use_container_width=True)

#     st.markdown("#### Cluster Feature Importance (Between-Cluster Variance)")
#     if not fi_df.empty:
#         fi_top = fi_df.head(9).sort_values("importance_pct", ascending=True)
#         import plotly.graph_objects as go

#         fig_fi = go.Figure(
#             go.Bar(
#                 y=fi_top["feature"],
#                 x=fi_top["importance_pct"],
#                 orientation="h",
#                 marker=dict(color="#2D6A4F", line=dict(width=0)),
#                 text=[f"{v:.1f}%" for v in fi_top["importance_pct"]],
#                 textposition="outside",
#             )
#         )
#         fig_fi.update_layout(
#             template="plotly_dark",
#             paper_bgcolor="#161B22",
#             plot_bgcolor="#161B22",
#             title="Clustering Feature Importance (%)",
#             xaxis_title="% Variance Explained",
#             margin=dict(l=20, r=20, t=40, b=20),
#             font=dict(color="#E6EDF3"),
#         )
#         st.plotly_chart(fig_fi, use_container_width=True)

#     st.markdown("#### Cluster Centroids")
#     st.dataframe(centroids, use_container_width=True, hide_index=True)

# # ── Tab 3: Distributions ─────────────────────────────────────────────────────
# with tab3:
#     c1, c2 = st.columns(2)
#     with c1:
#         st.plotly_chart(
#             distribution_bar(age_df, "age_group", "count", "Age Distribution", "#58A6FF"),
#             use_container_width=True,
#         )
#         st.plotly_chart(
#             distribution_bar(
#                 area_df, "area_bucket_sqft", "count", "Property Area Distribution (sqft)", "#F4A261"
#             ),
#             use_container_width=True,
#         )
#     with c2:
#         st.plotly_chart(
#             distribution_bar(
#                 price_df, "price_bucket", "count", "Sale Price Distribution", "#2D6A4F"
#             ),
#             use_container_width=True,
#         )
#         st.plotly_chart(
#             distribution_bar(rfm_df, "rfm_band", "count", "RFM Score Distribution", "#E63946"),
#             use_container_width=True,
#         )

# # ── Tab 4: Explorer ───────────────────────────────────────────────────────────
# with tab4:
#     st.markdown("#### Interactive Buyer Explorer")
#     num_cols = [
#         c
#         for c in [
#             "avg_price",
#             "avg_area",
#             "investment_score",
#             "satisfaction",
#             "rfm_total",
#             "recency_days",
#             "age",
#         ]
#         if c in df_f.columns
#     ]
#     c5, c6, c7 = st.columns(3)
#     x_ax = c5.selectbox("X-axis", num_cols, index=0)
#     y_ax = c6.selectbox("Y-axis", num_cols, index=1 if len(num_cols) > 1 else 0)
#     size_ = c7.selectbox("Bubble size", num_cols, index=2 if len(num_cols) > 2 else 0)

#     import plotly.express as px

#     sample = df_f.sample(min(800, len(df_f)), random_state=42)
#     fig_sc = px.scatter(
#         sample,
#         x=x_ax,
#         y=y_ax,
#         size=size_,
#         color="segment_name",
#         color_discrete_map=SEGMENT_COLORS,
#         hover_data=["client_id", "country", "investment_tier"],
#         template="plotly_dark",
#         opacity=0.7,
#     )
#     fig_sc.update_layout(
#         paper_bgcolor="#161B22",
#         plot_bgcolor="#161B22",
#         font=dict(color="#E6EDF3"),
#         margin=dict(l=20, r=20, t=40, b=20),
#     )
#     st.plotly_chart(fig_sc, use_container_width=True)

#     with st.expander("🔍 Raw data table (filtered)"):
#         st.dataframe(df_f.head(200), use_container_width=True, hide_index=True)
#         st.download_button(
#             "⬇️ Download filtered data",
#             data=df_to_csv_bytes(df_f),
#             file_name="filtered_buyers.csv",
#             mime="text/csv",
#         )
