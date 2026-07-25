"""
Page 6 — SHAP Explainability Center
Feature importance, dependence plots, interaction heatmap, top drivers, summary plots.
"""

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import P_SHAP
from src.config.filters import render_global_sidebar, apply_global_filters
from src.utils.data_loader import (
    load_shap_importance,
    load_shap_summary,
    load_shap_dependence,
    load_shap_interactions,
    load_top_drivers,
    df_to_csv_bytes,
)
from components.charts import (
    shap_importance_bar,
    shap_dependence_scatter,
    shap_waterfall,
)


def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

st.markdown(
    """
<div class="page-header">
  <h1>🔬 SHAP Explainability Center</h1>
  <p class="subtitle">TreeExplainer · Feature importance · Dependence plots · Interaction analysis · Investment propensity drivers</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Load ─────────────────────────────────────────────────────────────────────
shap_imp = load_shap_importance()
shap_sum = load_shap_summary()
dep_df = load_shap_dependence()
int_df = load_shap_interactions()
drivers = load_top_drivers()

# ── Early exit guard ──────────────────────────────────────────────────────────
if shap_imp.empty:
    st.info(
        "⚠️ SHAP artifacts not found.\n\n"
        "Run `python scripts/train.py` from the project root to generate all dashboard artifacts, "
        "then refresh this page."
    )
    st.stop()

# ── Explainability intro ─────────────────────────────────────────────────────────
st.markdown(
    """
<div class="callout callout-info">
  <span>ℹ️</span>
  <span>
    <b>SHAP (SHapley Additive exPlanations)</b> quantifies each feature's contribution
    to individual predictions. Mean |SHAP| values represent average feature impact on
    the investment intent probability score across the training dataset.
  </span>
</div>
""",
    unsafe_allow_html=True,
)

# ── Top KPIs ───────────────────────────────────────────────────────────────────
top_feat = shap_imp.iloc[0].to_dict() if not shap_imp.empty else {}
c1, c2, c3, c4 = st.columns(4)
c1.metric("Top SHAP Feature", str(top_feat.get("feature", "N/A")))
c2.metric("Top Mean |SHAP|", f"{top_feat.get('mean_abs_shap', 0):.4f}")
c3.metric("Features Analysed", str(len(shap_imp)))
c4.metric("Top Feature Share", f"{top_feat.get('pct', 0):.1f}%")

st.divider()

# ── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🏅 Feature Importance",
        "🔗 Dependence Plots",
        "🧲 Interactions",
        "🎯 Top Drivers",
        "🖼️ Visual Assets",
    ]
)

# Tab 1 — Feature Importance
with tab1:
    top_n = st.slider("Top N features", 3, len(shap_imp), min(10, len(shap_imp)), key="shap_n")
    st.plotly_chart(shap_importance_bar(shap_imp, top_n=top_n), use_container_width=True)

    # Importance breakdown table
    st.markdown("#### Feature Importance Detail")
    display = shap_imp.copy()
    display["mean_abs_shap"] = display["mean_abs_shap"].apply(lambda v: f"{v:.6f}")
    display["pct"] = display["pct"].apply(lambda v: f"{v:.2f}%")
    st.dataframe(display, use_container_width=True, hide_index=True)

    # Cumulative importance chart
    cum = shap_imp.copy()
    cum["cumulative_pct"] = cum["pct"].cumsum()
    fig_cum = go.Figure()
    fig_cum.add_trace(
        go.Bar(
            x=cum["feature"],
            y=cum["pct"],
            name="Individual %",
            marker_color="#2D6A4F",
        )
    )
    fig_cum.add_trace(
        go.Scatter(
            x=cum["feature"],
            y=cum["cumulative_pct"],
            name="Cumulative %",
            line=dict(color="#F4A261", width=2),
            yaxis="y2",
        )
    )
    fig_cum.update_layout(
        template="plotly_dark",
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        title="Cumulative SHAP Feature Importance",
        xaxis_tickangle=-30,
        yaxis=dict(title="Individual Contribution (%)"),
        yaxis2=dict(
            title="Cumulative (%)", overlaying="y", side="right", range=[0, 110], showgrid=False
        ),
        font=dict(color="#E6EDF3"),
        margin=dict(l=20, r=60, t=40, b=60),
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig_cum, use_container_width=True)

# Tab 2 — Dependence
with tab2:
    features_available = dep_df["feature"].unique().tolist() if not dep_df.empty else []
    if features_available:
        selected_feat = st.selectbox("Select feature", features_available)
        st.plotly_chart(shap_dependence_scatter(dep_df, selected_feat), use_container_width=True)
        st.markdown(
            f"**Interpretation:** This plot shows how `{selected_feat}` values affect the "
            "investment intent probability. Positive SHAP values push the prediction towards "
            "'investor', negative towards 'home buyer'."
        )
    else:
        st.info("Dependence data not available.")

# Tab 3 — Interactions
with tab3:
    if not int_df.empty and len(int_df) > 1:
        import pandas as pd

        top_int = int_df.nlargest(20, int_df.columns[-1]).copy()
        st.markdown("#### Top Feature Interactions (SHAP Correlation Proxy)")
        st.dataframe(top_int, use_container_width=True, hide_index=True)

        # Heatmap of interactions
        all_feats = list(set(int_df["feature_a"].tolist() + int_df["feature_b"].tolist()))
        import numpy as np

        mat = pd.DataFrame(0.0, index=all_feats, columns=all_feats)
        for _, row in int_df.iterrows():
            mat.loc[row["feature_a"], row["feature_b"]] = row[int_df.columns[-1]]
            mat.loc[row["feature_b"], row["feature_a"]] = row[int_df.columns[-1]]
        fig_heat = go.Figure(
            go.Heatmap(
                z=mat.values,
                x=mat.columns.tolist(),
                y=mat.index.tolist(),
                colorscale="RdBu",
                zmid=0,
                hovertemplate="%{y} ↔ %{x}: %{z:.3f}<extra></extra>",
                colorbar=dict(title="Correlation"),
            )
        )
        fig_heat.update_layout(
            template="plotly_dark",
            paper_bgcolor="#161B22",
            plot_bgcolor="#161B22",
            title="Feature Interaction Heatmap",
            font=dict(color="#E6EDF3"),
            margin=dict(l=20, r=20, t=40, b=80),
            xaxis_tickangle=-45,
        )
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info(
            "Interaction data uses single-row proxy (live SHAP not computed). "
            "Run with `shap` installed for full interaction analysis."
        )

# Tab 4 — Top Drivers
with tab4:
    st.plotly_chart(shap_waterfall(drivers), use_container_width=True)

    st.markdown("#### 🎯 Business Interpretation of Top Drivers")
    for _, row in drivers.iterrows():
        feat = row["feature"]
        shap_v = row["mean_abs_shap"]
        pct = row["pct"]
        direc = row.get("direction", "")
        color = "#2EA043" if "Increases" in str(direc) else "#F85149"
        arrow = "↑" if "Increases" in str(direc) else "↓"
        st.markdown(
            f"""<div class="insight-card" style="border-left:3px solid {color}">
                <b style="color:{color}">{arrow} {feat}</b>
                &nbsp;&mdash;&nbsp;
                Mean |SHAP| = {shap_v:.4f} ({pct:.1f}% of total importance)
                <br><span style="color:#8B949E;font-size:0.85rem">{direc}</span>
            </div>""",
            unsafe_allow_html=True,
        )

    st.download_button(
        "⬇️ Download Top Drivers",
        data=df_to_csv_bytes(drivers),
        file_name="top_drivers.csv",
        mime="text/csv",
    )

# Tab 5 — Visual Assets
with tab5:
    st.markdown("#### 🖼️ SHAP Plots from Notebook")
    plots = [
        ("SHAP Summary + Beeswarm", P_SHAP / "shap_summary.png"),
        ("SHAP Dependence (Top-2)", P_SHAP / "shap_dependence.png"),
    ]
    cols = st.columns(2)
    for col, (title, path) in zip(cols, plots):
        if path.exists():
            col.image(str(path), caption=title, use_container_width=True)
        else:
            col.info(f"{title} not found")
