"""
Page 8 — Executive Recommendations
AI-driven insights engine, strategic actions, storytelling, download reports.
"""

import sys
import json
import io
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config.settings import SEGMENT_COLORS, P_INSIGHTS
from src.config.filters import render_global_sidebar, apply_global_filters
from src.utils.data_loader import (
    load_executive_insights,
    load_executive_story,
    load_segment_summary,
    load_kpis,
    load_cluster_metrics,
    df_to_csv_bytes,
)
from components.kpi_cards import insight_card


def _css():
    p = Path(__file__).resolve().parent.parent / "assets" / "style.css"
    if p.exists():
        st.markdown(f"<style>{p.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_css()

st.markdown(
    """
<div class="page-header">
  <h1>📋 Executive Recommendations</h1>
  <p class="subtitle">AI-driven insights engine &nbsp;·&nbsp; Strategic opportunities &nbsp;·&nbsp; Risk register &nbsp;·&nbsp; Action roadmap</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Load ─────────────────────────────────────────────────────────────────────
insights = load_executive_insights()
story = load_executive_story()
seg = load_segment_summary()
kpis = load_kpis()
clust_m = load_cluster_metrics()

# ── Executive AI Score Card ────────────────────────────────────────────────────────
st.markdown("### 🧭 Executive Analytics Scorecard")
st.markdown(
    f"""
    <div class="story-block">
        <h3>📖 Strategic Overview</h3>
        <p style="font-size:0.95rem;line-height:1.8">{story.get('executive_summary', '')}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Live data summary
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Top Revenue Segment", insights.get("top_revenue_segment", "N/A"))
c2.metric("Highest Invest Segment", insights.get("highest_investment_segment", "N/A"))
c3.metric("Fastest Growing", insights.get("fastest_growing_segment", "N/A"))
c4.metric("Avg Investment Score", f"{insights.get('avg_investment_score', 0):.1f} / 100")
c5.metric("Loan Exposure", f"{insights.get('portfolio_loan_exposure_pct', 0):.1f}%")

st.divider()

# ── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["💡 Opportunities", "⚠️ Risk Register", "🎯 Actions", "📋 Story Report", "⬇️ Downloads"]
)

# Tab 1 — Opportunities
with tab1:
    st.markdown("### 💡 Top Opportunities")
    opportunities = story.get("opportunities", []) + insights.get("top_opportunities", [])
    unique_opps = list(dict.fromkeys(opportunities))
    for i, opp in enumerate(unique_opps, 1):
        insight_card("", opp, "opportunity", i)

    st.markdown("### 💹 Revenue Optimisation Opportunities")
    seg_sorted = seg.sort_values("avg_inv_score", ascending=False)
    for _, row in seg_sorted.iterrows():
        seg_name = row["segment_name"]
        color = SEGMENT_COLORS.get(seg_name, "#888")
        avg_score = row.get("avg_inv_score", 0)
        invest_pct = row.get("invest_pct", 0)
        count = int(row.get("count", 0))
        rev = row.get("total_revenue", 0)
        opp_text = (
            f"**{seg_name}** ({count:,} buyers, {invest_pct:.1f}% investment rate) — "
            f"Portfolio value ${rev/1e6:.1f}M. Avg investment score {avg_score:.1f}/100. "
        )
        if invest_pct >= 35:
            opp_text += "🎯 High-priority: strong investment propensity. Deploy premium offerings immediately."
        elif avg_score >= 50:
            opp_text += "📈 Medium-priority: high capacity, moderate intent. Nurturing campaigns recommended."
        else:
            opp_text += "📌 Standard: focus on retention and loan product upsell."
        st.markdown(
            f"""<div class="insight-card" style="border-left:3px solid {color}">
                <p style="margin:0;font-size:0.9rem">{opp_text}</p>
            </div>""",
            unsafe_allow_html=True,
        )

# Tab 2 — Risks
with tab2:
    st.markdown("### ⚠️ Risk Register")
    all_risks = story.get("risks", []) + insights.get("top_risks", [])
    unique_risks = list(dict.fromkeys(all_risks))
    for i, risk in enumerate(unique_risks, 1):
        insight_card("", risk, "risk", i)

    st.markdown("### 📊 Risk Heatmap")
    risk_matrix = pd.DataFrame(
        [
            {
                "Risk": "Interest rate rise",
                "Probability": "Medium",
                "Impact": "High",
                "Severity": 7,
            },
            {
                "Risk": "Geographic concentration",
                "Probability": "Medium",
                "Impact": "Medium",
                "Severity": 5,
            },
            {
                "Risk": "Segment boundary instability",
                "Probability": "Low",
                "Impact": "Medium",
                "Severity": 3,
            },
            {
                "Risk": "Data quality degradation",
                "Probability": "Low",
                "Impact": "High",
                "Severity": 4,
            },
        ]
    )
    import plotly.graph_objects as go

    fig_heat = go.Figure(
        go.Bar(
            y=risk_matrix["Risk"],
            x=risk_matrix["Severity"],
            orientation="h",
            marker=dict(
                color=risk_matrix["Severity"],
                colorscale=[[0, "#2D6A4F"], [0.5, "#D29922"], [1, "#F85149"]],
                cmin=0,
                cmax=10,
                showscale=True,
                colorbar=dict(title="Severity"),
                line=dict(width=0),
            ),
            text=[
                f"{r['Probability']} probability / {r['Impact']} impact"
                for _, r in risk_matrix.iterrows()
            ],
            textposition="outside",
        )
    )
    fig_heat.update_layout(
        template="plotly_dark",
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        title="Risk Severity Matrix",
        xaxis_title="Severity Score (0-10)",
        yaxis_title="",
        font=dict(color="#E6EDF3"),
        margin=dict(l=20, r=120, t=40, b=20),
        xaxis=dict(range=[0, 12]),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# Tab 3 — Actions
with tab3:
    st.markdown("### 🔮 Strategic Roadmap")

    # Timeline
    roadmap = [
        {
            "timeline": "0–3 Months",
            "phase": "Immediate",
            "actions": [
                recommendations for recommendations in insights.get("recommended_actions", [])[:2]
            ]
            + story.get("strategic_recommendations", [])[:1],
            "color": "#E63946",
        },
        {
            "timeline": "3–9 Months",
            "phase": "Medium-Term",
            "actions": story.get("strategic_recommendations", [])[1:2],
            "color": "#D29922",
        },
        {
            "timeline": "9–18 Months",
            "phase": "Long-Term",
            "actions": story.get("strategic_recommendations", [])[2:],
            "color": "#2D6A4F",
        },
    ]

    for phase in roadmap:
        st.markdown(
            f"""<div class="kpi-card" style="border-left:3px solid {phase['color']};margin-bottom:20px">
                <div style="display:flex;gap:12px;align-items:center;margin-bottom:8px">
                    <span style="background:{phase['color']}22;color:{phase['color']};
                        border:1px solid {phase['color']};border-radius:4px;
                        padding:3px 10px;font-size:0.7rem;font-weight:700;
                        text-transform:uppercase;letter-spacing:1px">
                        {phase['timeline']}
                    </span>
                    <b style="color:#E6EDF3">{phase['phase']}</b>
                </div>
                {''.join([f"<p style='margin:4px 0;color:#C9D1D9;font-size:0.88rem'>‣ {a}</p>" for a in phase['actions']])}
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("### 📌 Tactical Recommendations by Segment")
    try:
        from src.utils.data_loader import load_html

        recs_path = P_INSIGHTS.parent / "insights" / "segment_recommendations.csv"
        if recs_path.exists():
            recs_df = pd.read_csv(recs_path)
            for _, row in recs_df.iterrows():
                seg_n = row.get("segment_name", "")
                color = row.get("color", SEGMENT_COLORS.get(seg_n, "#888"))
                st.markdown(
                    f"""<div class="insight-card" style="border-left:3px solid {color}">
                        <b style="color:{color}">{seg_n}</b><br>
                        <span style="font-size:0.85rem;color:#C9D1D9">
                            🎯 {row.get('primary_action','')}<br>
                            📲 {row.get('channel_focus','')}<br>
                            ⚠️ {row.get('risk_flag','')}
                        </span>
                    </div>""",
                    unsafe_allow_html=True,
                )
    except Exception:
        pass

# Tab 4 — Story Report
with tab4:
    st.markdown("### 📖 Full Executive Story Report")

    # Summary block
    st.markdown(
        f"""<div class="story-block">
            <h3>🏛️ Executive Summary</h3>
            <p>{story.get('executive_summary', '')}</p>
        </div>""",
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 📌 Key Findings")
        for i, finding in enumerate(story.get("key_findings", []), 1):
            insight_card("", finding, "finding", i)

    with col_b:
        st.markdown("#### 👀 Risk Areas")
        for i, risk in enumerate(story.get("risks", []), 1):
            insight_card("", risk, "risk", i)

    st.markdown("#### 🌟 Opportunities")
    for i, opp in enumerate(story.get("opportunities", []), 1):
        insight_card("", opp, "opportunity", i)

    st.markdown("#### 🚀 Strategic Recommendations")
    for i, rec in enumerate(story.get("strategic_recommendations", []), 1):
        insight_card("", rec, "recommendation", i)

# Tab 5 — Downloads
with tab5:
    st.markdown("### ⬇️ Export Center")
    st.markdown("Download any asset from the dashboard:")

    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        st.markdown("**📊 Data Assets**")
        st.download_button(
            "⬇️ Executive KPIs (JSON)",
            data=json.dumps(kpis, indent=2).encode("utf-8"),
            file_name="executive_kpis.json",
            mime="application/json",
        )
        st.download_button(
            "⬇️ Segment Summary (CSV)",
            data=df_to_csv_bytes(seg),
            file_name="segment_summary.csv",
            mime="text/csv",
        )

    with col_d2:
        st.markdown("**🧠 AI Insights**")
        st.download_button(
            "⬇️ Executive Insights (JSON)",
            data=json.dumps(insights, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="executive_insights.json",
            mime="application/json",
        )
        st.download_button(
            "⬇️ Executive Story (JSON)",
            data=json.dumps(story, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name="executive_story.json",
            mime="application/json",
        )

    with col_d3:
        st.markdown("**📊 Model Assets**")
        from src.utils.data_loader import load_feature_importance, load_model_a_metrics

        fi = load_feature_importance()
        ma = load_model_a_metrics()
        st.download_button(
            "⬇️ Feature Importance (CSV)",
            data=df_to_csv_bytes(fi),
            file_name="feature_importance.csv",
            mime="text/csv",
        )
        st.download_button(
            "⬇️ Model A Metrics (JSON)",
            data=json.dumps(ma, indent=2).encode("utf-8"),
            file_name="model_a_metrics.json",
            mime="application/json",
        )

    st.divider()
    st.markdown(
        f"""
        <div class="dashboard-footer">
            Parcl Buyer Segmentation Intelligence v3.0 &nbsp;·&nbsp;
            Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;·&nbsp;
            Powered by XGBoost · SHAP · K-Means · Optuna · Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )
