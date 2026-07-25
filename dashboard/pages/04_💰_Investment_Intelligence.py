"""
Page 4 — Investment Intelligence
Investment scoring, tier analysis, propensity modelling, RFM deep dive.
"""

import sys
from pathlib import Path

import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import SEGMENT_COLORS, fmt_money, fmt_pct, fmt_num, P_EXPORTS
from src.config.filters import render_global_sidebar, apply_global_filters
from src.utils.data_loader import (
    load_full_dataset,
    load_prediction_sample,
    load_segment_summary,
    load_html,
    df_to_csv_bytes,
)
from components.charts import (
    investment_score_violin,
    investment_tier_bar,
    intent_proba_histogram,
    rfm_segment_bar,
)
from components.kpi_cards import metric_row


def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

st.markdown(
    """
<div class="page-header">
  <h1>💰 Investment Intelligence</h1>
  <p class="subtitle">Composite investment scoring &nbsp;·&nbsp; Tier classification &nbsp;·&nbsp; Propensity modelling &nbsp;·&nbsp; RFM analytics</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Load ─────────────────────────────────────────────────────────────────────
df = load_full_dataset()
df = apply_global_filters(df)
render_global_sidebar(df)
df_pred = load_prediction_sample()
seg = load_segment_summary()

# ── Sidebar filters ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Filters")
    seg_filter = st.multiselect(
        "Segments", list(SEGMENT_COLORS.keys()), default=list(SEGMENT_COLORS.keys())
    )
    score_min, score_max = st.slider("Investment Score Range", 0, 100, (0, 100), step=5)

# ── Apply filters ─────────────────────────────────────────────────────────────
df_f = df[df["segment_name"].isin(seg_filter)].copy()
if "investment_score" in df_f.columns:
    df_f = df_f[(df_f["investment_score"] >= score_min) & (df_f["investment_score"] <= score_max)]
st.caption(f"Showing **{len(df_f):,}** of {len(df):,} buyers.")

# ── KPI strip ─────────────────────────────────────────────────────────────────
st.markdown("### 📊 Score Overview")
c1, c2, c3, c4, c5 = st.columns(5)
if "investment_score" in df_f.columns:
    c1.metric("Avg Investment Score", f"{df_f['investment_score'].mean():.1f} / 100")
    c2.metric("Median Score", f"{df_f['investment_score'].median():.1f}")
    c3.metric(
        "Platinum Buyers",
        (
            f"{(df_f.get('investment_tier') == 'Platinum').sum():,}"
            if "investment_tier" in df_f.columns
            else "N/A"
        ),
    )
    c4.metric(
        "Gold Buyers",
        (
            f"{(df_f.get('investment_tier') == 'Gold').sum():,}"
            if "investment_tier" in df_f.columns
            else "N/A"
        ),
    )
if "investment_pct" in df_f.columns:
    c5.metric("Investment Rate", fmt_pct(df_f["investment_pct"].mean()))

st.divider()

# ── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["🏅 Investment Scores", "🏄 RFM Analysis", "🎯 Intent Propensity", "🔍 Buyer Lookup"]
)

# Tab 1 — Scores
with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(investment_score_violin(df_f), use_container_width=True)
    with col2:
        # Investment score histogram
        fig_hist = go.Figure()
        for seg_name, color in SEGMENT_COLORS.items():
            sub = df_f[df_f["segment_name"] == seg_name]["investment_score"].dropna()
            if sub.empty:
                continue
            fig_hist.add_trace(
                go.Histogram(
                    x=sub,
                    name=seg_name,
                    opacity=0.7,
                    marker_color=color,
                    xbins=dict(size=5),
                    hovertemplate=f"<b>{seg_name}</b><br>Score: %{{x}}<br>Count: %{{y}}<extra></extra>",
                )
            )
        fig_hist.update_layout(
            barmode="overlay",
            template="plotly_dark",
            paper_bgcolor="#161B22",
            plot_bgcolor="#161B22",
            title="Investment Score Histogram by Segment",
            xaxis_title="Investment Score",
            yaxis_title="Count",
            font=dict(color="#E6EDF3"),
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    st.plotly_chart(investment_tier_bar(df_f), use_container_width=True)

    # Score composition breakdown
    st.markdown("#### 🔧 Investment Score Formula")
    weights = {
        "Property Price": 30,
        "Property Area": 20,
        "Satisfaction": 15,
        "RFM Score": 20,
        "No Loan": 10,
        "# Properties": 5,
    }
    wfig = go.Figure(
        go.Pie(
            labels=list(weights.keys()),
            values=list(weights.values()),
            hole=0.5,
            marker=dict(
                colors=["#2D6A4F", "#1D3557", "#457B9D", "#F4A261", "#E63946", "#A8DADC"],
                line=dict(color="#0D1117", width=2),
            ),
        )
    )
    wfig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#161B22",
        title="Score Component Weights",
        font=dict(color="#E6EDF3"),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(wfig, use_container_width=True)

# Tab 2 — RFM
with tab2:
    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(rfm_segment_bar(df_f), use_container_width=True)
    with col4:
        # RFM score scatter
        if "rfm_total" in df_f.columns and "investment_score" in df_f.columns:
            sample = df_f.sample(min(600, len(df_f)), random_state=42)
            fig_rfm_sc = px.scatter(
                sample,
                x="rfm_total",
                y="investment_score",
                color="segment_name",
                color_discrete_map=SEGMENT_COLORS,
                opacity=0.6,
                template="plotly_dark",
                title="RFM Score vs Investment Score",
                hover_data=["client_id", "country"] if "client_id" in sample.columns else [],
            )
            fig_rfm_sc.update_layout(
                paper_bgcolor="#161B22",
                plot_bgcolor="#161B22",
                font=dict(color="#E6EDF3"),
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_rfm_sc, use_container_width=True)

    # RFM treemap from HTML
    with st.expander("🧩 RFM Treemap (Interactive)"):
        html_rfm = load_html(P_EXPORTS.parent / "data" / "rfm_treemap.html")
        st.components.v1.html(html_rfm, height=500)

# Tab 3 — Intent Propensity
with tab3:
    st.plotly_chart(intent_proba_histogram(df_f), use_container_width=True)

    # Confidence breakdown
    if "confidence" in df_pred.columns:
        conf_counts = df_pred["confidence"].value_counts().reset_index()
        conf_counts.columns = ["confidence", "count"]
        conf_colors = {"High": "#2D6A4F", "Medium": "#D29922", "Low": "#E63946"}
        cfig = go.Figure(
            go.Bar(
                x=conf_counts["confidence"],
                y=conf_counts["count"],
                marker_color=[conf_colors.get(c, "#888") for c in conf_counts["confidence"]],
                text=conf_counts["count"],
                textposition="outside",
            )
        )
        cfig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#161B22",
            plot_bgcolor="#161B22",
            title="Prediction Confidence Distribution",
            xaxis_title="Confidence",
            yaxis_title="Buyers",
            font=dict(color="#E6EDF3"),
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(cfig, use_container_width=True)

    st.markdown("#### 📊 Score vs Intent Probability")
    if "intent_proba_cal" in df_f.columns and "investment_score" in df_f.columns:
        sample2 = df_f.sample(min(500, len(df_f)), random_state=42)
        fig_sp = px.scatter(
            sample2,
            x="investment_score",
            y="intent_proba_cal",
            color="segment_name",
            color_discrete_map=SEGMENT_COLORS,
            opacity=0.6,
            template="plotly_dark",
            title="Investment Score vs Calibrated Intent Probability",
        )
        fig_sp.add_hline(
            y=0.5, line_dash="dash", line_color="#F85149", annotation_text="Decision boundary"
        )
        fig_sp.update_layout(
            paper_bgcolor="#161B22",
            plot_bgcolor="#161B22",
            font=dict(color="#E6EDF3"),
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_sp, use_container_width=True)

# Tab 4 — Buyer Lookup
with tab4:
    st.markdown("#### 🔍 Individual Buyer Lookup")
    search = st.text_input("🔍 Search by Client ID", placeholder="e.g. C0001")
    if search:
        match = df_f[
            df_f.get("client_id", df_f.index.astype(str))
            .astype(str)
            .str.contains(search, case=False)
        ]
        if not match.empty:
            st.dataframe(match, use_container_width=True, hide_index=True)
        else:
            st.info("No matching buyers found.")

    st.markdown("#### 📊 High-Intent Buyers (score ≥ 70)")
    if "investment_score" in df_f.columns:
        high = df_f[df_f["investment_score"] >= 70].sort_values("investment_score", ascending=False)
        st.dataframe(high.head(50), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download High-Intent List",
            data=df_to_csv_bytes(high),
            file_name="high_intent_buyers.csv",
            mime="text/csv",
        )
