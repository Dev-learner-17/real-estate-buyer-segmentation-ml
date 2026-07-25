"""
Page 7 — Data Quality Center
Missing values, outliers, class balance, feature distributions, audit report.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import P_METADATA
from src.config.filters import render_global_sidebar, apply_global_filters
from src.utils.data_loader import (
    load_data_quality,
    load_feature_dictionary,
    load_full_dataset,
    df_to_csv_bytes,
)


def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

st.markdown(
    """
<div class="page-header">
  <h1>📊 Data Quality Center</h1>
  <p class="subtitle">Missing values · Outlier detection · Feature distributions · Class balance · Data audit</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Load ─────────────────────────────────────────────────────────────────────
quality = load_data_quality()
feat_dict = load_feature_dictionary()
df = load_full_dataset()
df = apply_global_filters(df)
render_global_sidebar(df)

datasets = quality.get("datasets", {})

# ── Overview strip ────────────────────────────────────────────────────────────
st.markdown("### 📌 Dataset Overview")
if datasets:
    cols = st.columns(len(datasets))
    for col, (ds_name, ds_info) in zip(cols, datasets.items()):
        mv = len(ds_info.get("missing_values", {}))
        dup = ds_info.get("duplicates", 0)
        n_rows = ds_info.get("n_rows", 0)
        n_cols = ds_info.get("n_cols", 0)
        health = "🟢" if mv == 0 and dup == 0 else ("🟡" if mv < 3 else "🔴")
        col.markdown(
            f"""<div class="kpi-card" style="border-left:3px solid #58A6FF">
                <div class="kpi-icon">{health}</div>
                <div class="kpi-label">{ds_name}</div>
                <div class="kpi-value" style="font-size:1.1rem">{n_rows:,} rows</div>
                <div style="color:#8B949E;font-size:0.8rem">{n_cols} columns</div>
                <div style="color:#8B949E;font-size:0.8rem">{mv} features with missing · {dup} dups</div>
            </div>""",
            unsafe_allow_html=True,
        )

st.divider()

# ── Dataset selector ────────────────────────────────────────────────────────────
if not datasets:
    st.info(
        "⚠️ Data Quality report not found.\n\n"
        "Run `python scripts/train.py` from the project root to generate all dashboard artifacts, "
        "then refresh this page."
    )
    st.stop()

selected_ds = st.selectbox("Select Dataset", list(datasets.keys()))
ds = datasets[selected_ds]

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🟡 Missing Values",
        "🟥 Outliers",
        "⚖️ Class Balance",
        "📈 Distributions",
        "📖 Feature Dictionary",
    ]
)

# Tab 1 — Missing
with tab1:
    mv = ds.get("missing_values", {})
    if mv:
        mv_df = pd.DataFrame(
            [
                {"Feature": k, "Missing Count": v["count"], "Missing %": f"{v['pct']:.2f}%"}
                for k, v in mv.items()
            ]
        ).sort_values("Missing Count", ascending=False)
        st.markdown(f"**{len(mv_df)} features with missing values:**")
        fig_mv = go.Figure(
            go.Bar(
                x=[r["Feature"] for _, r in mv_df.iterrows()],
                y=[v["count"] for v in mv.values()],
                marker=dict(color="#F85149", line=dict(width=0)),
                text=[f"{v['pct']:.1f}%" for v in mv.values()],
                textposition="outside",
            )
        )
        fig_mv.update_layout(
            template="plotly_dark",
            paper_bgcolor="#161B22",
            plot_bgcolor="#161B22",
            title="Missing Values by Feature",
            xaxis_title="Feature",
            yaxis_title="Missing Count",
            font=dict(color="#E6EDF3"),
            margin=dict(l=20, r=20, t=40, b=60),
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_mv, use_container_width=True)
        st.dataframe(mv_df, use_container_width=True, hide_index=True)
    else:
        st.success(f"✅ No missing values detected in {selected_ds}")

# Tab 2 — Outliers
with tab2:
    outliers = ds.get("outliers_iqr", {})
    if outliers:
        out_df = pd.DataFrame(
            [
                {
                    "Feature": k,
                    "Outlier Count": v,
                    "Outlier %": f"{v/ds['n_rows']*100:.2f}%" if ds["n_rows"] > 0 else "N/A",
                }
                for k, v in outliers.items()
                if v > 0
            ]
        ).sort_values("Outlier Count", ascending=False)

        if not out_df.empty:
            fig_out = go.Figure(
                go.Bar(
                    x=out_df["Feature"],
                    y=out_df["Outlier Count"],
                    marker=dict(
                        color=out_df["Outlier Count"],
                        colorscale="OrRd",
                        showscale=True,
                        line=dict(width=0),
                    ),
                    text=out_df["Outlier %"],
                    textposition="outside",
                )
            )
            fig_out.update_layout(
                template="plotly_dark",
                paper_bgcolor="#161B22",
                plot_bgcolor="#161B22",
                title="Outlier Count by Feature (IQR Method)",
                xaxis_title="Feature",
                yaxis_title="# Outliers",
                font=dict(color="#E6EDF3"),
                margin=dict(l=20, r=20, t=40, b=60),
                xaxis_tickangle=-30,
            )
            st.plotly_chart(fig_out, use_container_width=True)
            st.dataframe(out_df, use_container_width=True, hide_index=True)
        else:
            st.success("✅ No IQR outliers detected.")
    else:
        st.info("Outlier data not available.")

# Tab 3 — Class Balance
with tab3:
    cb = ds.get("class_balance", {})
    if cb:
        fig_cb = go.Figure(
            go.Pie(
                labels=["Investors", "Home Buyers"],
                values=[cb.get("investors", 0), cb.get("home_buyers", 0)],
                hole=0.5,
                marker=dict(
                    colors=["#2D6A4F", "#1D3557"],
                    line=dict(color="#0D1117", width=2),
                ),
            )
        )
        fig_cb.update_layout(
            template="plotly_dark",
            paper_bgcolor="#161B22",
            title="Target Variable Class Balance (investment_pct ≥ 0.5)",
            font=dict(color="#E6EDF3"),
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_cb, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Investors", f"{cb.get('investors', 0):,}")
        c2.metric("Home Buyers", f"{cb.get('home_buyers', 0):,}")
        c3.metric("Investor %", f"{cb.get('investor_pct', 0):.1f}%")

        imbalance = cb.get("investors", 1) / max(cb.get("home_buyers", 1), 1)
        if imbalance < 0.5 or imbalance > 2.0:
            st.warning(
                f"⚠️ Class imbalance ratio = {imbalance:.2f}. "
                "XGBoost's `scale_pos_weight` parameter compensates for this."
            )
        else:
            st.success("✅ Class balance is within acceptable range.")
    else:
        st.info("Class balance data not available for this dataset.")

# Tab 4 — Distributions
with tab4:
    dists = ds.get("feature_distributions", {})
    if dists:
        feat_sel = st.selectbox("Feature", list(dists.keys()), key="dist_feat")
        fstats = dists[feat_sel]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean", f"{fstats.get('mean', 0):.3f}")
        c2.metric("Median", f"{fstats.get('median', 0):.3f}")
        c3.metric("Std", f"{fstats.get('std', 0):.3f}")
        c4.metric("Skew", f"{fstats.get('skew', 0):.3f}")

        # Draw a simulated distribution (actual data)
        if feat_sel in df.columns:
            vals = df[feat_sel].dropna()
            fig_dist = go.Figure(
                go.Histogram(
                    x=vals,
                    nbinsx=40,
                    marker=dict(color="#2D6A4F", line=dict(color="#0D1117", width=0.5)),
                    opacity=0.85,
                    hovertemplate="Bin: %{x}<br>Count: %{y}<extra></extra>",
                )
            )
            fig_dist.add_vline(
                x=fstats["mean"], line_dash="dash", line_color="#F4A261", annotation_text="Mean"
            )
            fig_dist.add_vline(
                x=fstats["median"], line_dash="dot", line_color="#58A6FF", annotation_text="Median"
            )
            fig_dist.update_layout(
                template="plotly_dark",
                paper_bgcolor="#161B22",
                plot_bgcolor="#161B22",
                title=f"Distribution of {feat_sel}",
                xaxis_title=feat_sel,
                yaxis_title="Count",
                font=dict(color="#E6EDF3"),
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        # Summary stats table
        stats_df = pd.DataFrame([fstats]).T.reset_index()
        stats_df.columns = ["Statistic", "Value"]
        stats_df["Value"] = stats_df["Value"].apply(lambda v: f"{float(v):.4f}")
        st.dataframe(stats_df, use_container_width=True, hide_index=True)
    else:
        st.info("Distribution data not available.")

# Tab 5 — Feature Dictionary
with tab5:
    st.markdown("#### 📖 Feature Dictionary (32 documented features)")
    search_feat = st.text_input("🔍 Search features", placeholder="e.g. rfm, price, investment")
    fd = feat_dict.copy()
    if search_feat:
        mask = fd.apply(
            lambda row: search_feat.lower() in " ".join(row.astype(str)).lower(), axis=1
        )
        fd = fd[mask]

    st.dataframe(fd, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Feature Dictionary",
        data=df_to_csv_bytes(feat_dict),
        file_name="feature_dictionary.csv",
        mime="text/csv",
    )

st.divider()

# Static assets
st.markdown("### 🖼️ EDA Visual Assets")
col_a, col_b = st.columns(2)
eda_cat = P_METADATA.parent / "data" / "eda_categorical.png"
eda_cor = P_METADATA.parent / "data" / "correlation_heatmap.png"
if eda_cat.exists():
    col_a.image(str(eda_cat), caption="Categorical Feature Distributions", use_container_width=True)
if eda_cor.exists():
    col_b.image(str(eda_cor), caption="Feature Correlation Heatmap", use_container_width=True)
