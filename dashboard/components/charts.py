"""
components/charts.py
====================
Centralised Plotly chart factories.
All charts share a consistent dark theme and return go.Figure objects.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config.settings import (
    PLOTLY_LAYOUT,
    PLOTLY_TEMPLATE,
    SEGMENT_COLORS,
    BRAND_BG,
    BRAND_CARD,
    BRAND_FG,
    BRAND_BORDER,
)


# ─── shared layout merger ────────────────────────────────────────────────────
def _layout(**overrides) -> dict:
    base = dict(PLOTLY_LAYOUT)
    base.update(overrides)
    return base


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 6:
        r, g, b = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
        return f"rgba({r},{g},{b},{alpha})"
    return hex_color


def _to_dataframe(data: pd.DataFrame | pd.Series | dict | list) -> pd.DataFrame:
    """Normalize chart input into a DataFrame."""
    if isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, pd.Series):
        df = data.to_frame().T
    else:
        df = pd.DataFrame(data)
    if not df.empty:
        df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]
    return df


def _find_segment_column(df: pd.DataFrame) -> str | None:
    """Find the segment label column across common naming variants."""
    if "segment_name" in df.columns:
        return "segment_name"

    for col in df.columns:
        if not isinstance(col, str):
            continue
        key = col.strip().lower()
        if key in {
            "segment",
            "segment_name",
            "cluster_name",
            "cluster",
            "label",
            "name",
            "archetype",
            "persona",
        }:
            return col

    for col in df.columns:
        if isinstance(col, str) and "segment" in col.strip().lower():
            return col

    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if len(non_numeric) == 1:
        return non_numeric[0]
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Segment charts
# ─────────────────────────────────────────────────────────────────────────────
def segment_donut(seg_df: pd.DataFrame) -> go.Figure:
    """Donut chart of segment distribution."""
    seg = _to_dataframe(seg_df)
    seg_col = _find_segment_column(seg)
    if seg_col is None or "count" not in seg.columns:
        fig = go.Figure()
        fig.update_layout(**_layout(title="Segment Distribution (data unavailable)"))
        return fig
    colors = [SEGMENT_COLORS.get(s, "#888") for s in seg[seg_col]]
    fig = go.Figure(
        go.Pie(
            labels=seg[seg_col],
            values=seg["count"],
            hole=0.62,
            marker=dict(colors=colors, line=dict(color=BRAND_BG, width=3)),
            textfont=dict(color=BRAND_FG, size=12),
            hovertemplate="<b>%{label}</b><br>Buyers: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig.update_layout(
        **_layout(
            title="Segment Distribution",
            showlegend=True,
            legend=dict(orientation="v", x=1.02, y=0.5),
        ),
        annotations=[
            dict(text="Segments", x=0.5, y=0.5, showarrow=False, font=dict(size=14, color=BRAND_FG))
        ],
    )
    return fig


def segment_revenue_bar(seg_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart: revenue by segment."""
    seg = _to_dataframe(seg_df)
    seg_col = _find_segment_column(seg)
    if seg_col is None or "total_revenue" not in seg.columns:
        fig = go.Figure()
        fig.update_layout(**_layout(title="Revenue by Segment (data unavailable)"))
        return fig
    seg = seg.sort_values("total_revenue")
    colors = [SEGMENT_COLORS.get(s, "#888") for s in seg[seg_col]]
    fig = go.Figure(
        go.Bar(
            y=seg[seg_col],
            x=seg["total_revenue"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"${v/1e6:.1f}M" for v in seg["total_revenue"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Revenue: $%{x:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_layout(
            title="Revenue by Segment",
            xaxis_title="Total Revenue (USD)",
            yaxis_title="",
            xaxis_tickprefix="$",
        )
    )
    return fig


def segment_heatmap(heatmap_df: pd.DataFrame) -> go.Figure:
    """Z-score heatmap of segment × feature profiles."""
    df = _to_dataframe(heatmap_df)
    if df.empty:
        fig = go.Figure()
        fig.update_layout(**_layout(title="Segment Profile Heatmap (no data)"))
        return fig

    seg_col = _find_segment_column(df)
    if seg_col is None:
        fig = go.Figure()
        fig.update_layout(
            **_layout(
                title=f"Segment Profile Heatmap (could not identify segment column — columns: {list(df.columns)})"
            )
        )
        return fig
    segs = df[seg_col].tolist()
    feats = [c for c in df.columns if c != seg_col and pd.api.types.is_numeric_dtype(df[c])]
    if not feats:
        fig = go.Figure()
        fig.update_layout(**_layout(title="Segment Profile Heatmap (no numeric feature columns)"))
        return fig
    z = df[feats].values
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=feats,
            y=segs,
            colorscale="RdBu",
            zmid=0,
            text=np.round(z, 2),
            texttemplate="%{text}",
            hovertemplate="<b>%{y}</b><br>%{x}: %{z:.2f}<extra></extra>",
            colorbar=dict(title="Z-score"),
        )
    )
    fig.update_layout(**_layout(title="Segment Profile Heatmap (Z-Score Normalised)"))
    return fig


def radar_chart(radar_df: pd.DataFrame) -> go.Figure:
    """Multi-segment radar/spider chart."""
    df = _to_dataframe(radar_df)
    if df.empty:
        fig = go.Figure()
        fig.update_layout(**_layout(title="Segment Profile Radar (no data)"))
        return fig

    seg_col = _find_segment_column(df)
    if seg_col is None:
        fig = go.Figure()
        fig.update_layout(
            **_layout(
                title=f"Segment Profile Radar (could not identify segment column — columns: {list(df.columns)})"
            )
        )
        return fig
    feat_cols = [c for c in df.columns if c != seg_col and pd.api.types.is_numeric_dtype(df[c])]
    if not feat_cols:
        fig = go.Figure()
        fig.update_layout(**_layout(title="Segment Profile Radar (no numeric feature columns)"))
        return fig
    labels = feat_cols + [feat_cols[0]]
    fig = go.Figure()
    for _, row in df.iterrows():
        seg = row.get(seg_col, "Unknown")
        vals = [row[c] for c in feat_cols] + [row[feat_cols[0]]]
        color = SEGMENT_COLORS.get(seg, "#888")
        fig.add_trace(
            go.Scatterpolar(
                r=vals,
                theta=labels,
                name=seg,
                line=dict(color=color, width=2),
                fill="toself",
                fillcolor=hex_to_rgba(color, 0.13),
                hovertemplate=f"<b>{seg}</b><br>%{{theta}}: %{{r:.3f}}<extra></extra>",
            )
        )
    fig.update_layout(
        **_layout(
            title="Segment Profile Radar",
            polar=dict(
                bgcolor=BRAND_CARD,
                radialaxis=dict(visible=True, range=[0, 1], color=BRAND_FG, gridcolor=BRAND_BORDER),
                angularaxis=dict(color=BRAND_FG, gridcolor=BRAND_BORDER),
            ),
            showlegend=True,
        ),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Geographic charts
# ─────────────────────────────────────────────────────────────────────────────
def country_choropleth(
    country_df: pd.DataFrame,
    color_col: str = "buyer_count",
    title: str = "Global Buyer Distribution",
) -> go.Figure:
    fig = px.choropleth(
        country_df,
        locations="country",
        locationmode="country names",
        color=color_col,
        hover_name="country",
        hover_data={
            "buyer_count": ":,",
            "avg_price": ":,.0f",
            "avg_inv_score": ":.1f",
            "invest_pct": ":.1f",
        },
        color_continuous_scale="Viridis",
        template=PLOTLY_TEMPLATE,
        title=title,
    )
    fig.update_layout(
        **_layout(
            geo=dict(
                bgcolor=BRAND_BG,
                lakecolor=BRAND_BG,
                showland=True,
                landcolor="#1C2128",
                showocean=True,
                oceancolor=BRAND_BG,
                showframe=False,
                showcountries=True,
                countrycolor=BRAND_BORDER,
            ),
        ),
    )
    return fig


def country_bar(country_df: pd.DataFrame, x_col: str, title: str) -> go.Figure:
    df = country_df.sort_values(x_col, ascending=True)
    fig = go.Figure(
        go.Bar(
            y=df["country"],
            x=df[x_col],
            orientation="h",
            marker=dict(
                color=df[x_col],
                colorscale="Viridis",
                showscale=False,
                line=dict(width=0),
            ),
            hovertemplate=f"<b>%{{y}}</b><br>{x_col}: %{{x:,.1f}}<extra></extra>",
        )
    )
    fig.update_layout(**_layout(title=title, yaxis_title="", margin=dict(l=100, r=20, t=40, b=20)))
    return fig


def country_segment_stacked(cs_df: pd.DataFrame) -> go.Figure:
    df = _to_dataframe(cs_df)

    # segment_name / pct should already be normalized by the loader, but
    # guard here too in case this is ever called with a raw DataFrame.
    if "segment_name" not in df.columns:
        seg_col = _find_segment_column(df)
        if seg_col is not None and seg_col != "segment_name":
            df = df.rename(columns={seg_col: "segment_name"})

    if "pct" not in df.columns:
        for cand in ("percentage", "pct_of_total", "percent", "share", "proportion"):
            if cand in df.columns:
                df = df.rename(columns={cand: "pct"})
                break
        else:
            for count_col in ("count", "buyer_count", "n", "total", "size", "num_buyers", "cnt"):
                if count_col in df.columns and "country" in df.columns:
                    df["pct"] = df.groupby("country")[count_col].transform(
                        lambda x: (x / x.sum()) * 100
                    )
                    break

    if "segment_name" not in df.columns or "country" not in df.columns:
        fig = go.Figure()
        fig.update_layout(
            **_layout(
                title=f"Segment Composition by Country (required columns missing — columns: {list(df.columns)})"
            )
        )
        return fig

    if "pct" not in df.columns:
        # Last resort: equal split so the chart still renders something sensible.
        df["pct"] = 100 / max(len(df), 1)

    fig = go.Figure()
    for seg, color in SEGMENT_COLORS.items():
        sub = df[df["segment_name"] == seg]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                name=seg,
                x=sub["country"],
                y=sub["pct"],
                marker_color=color,
                hovertemplate=f"<b>{seg}</b><br>%{{x}}: %{{y:.1f}}%<extra></extra>",
            )
        )
    fig.update_layout(
        **_layout(
            barmode="stack",
            title="Segment Composition by Country (%)",
            xaxis_title="Country",
            yaxis_title="Proportion (%)",
        )
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Investment charts
# ─────────────────────────────────────────────────────────────────────────────
def investment_score_violin(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for seg, color in SEGMENT_COLORS.items():
        sub = df[df["segment_name"] == seg]["investment_score"].dropna()
        if sub.empty:
            continue
        fig.add_trace(
            go.Violin(
                y=sub,
                name=seg,
                line_color=color,
                fillcolor=hex_to_rgba(color, 0.2),
                box_visible=True,
                meanline_visible=True,
                hovertemplate=f"<b>{seg}</b><br>Score: %{{y:.1f}}<extra></extra>",
            )
        )
    fig.update_layout(
        **_layout(
            title="Investment Score Distribution by Segment", yaxis_title="Investment Score (0–100)"
        )
    )
    return fig


def investment_tier_bar(df: pd.DataFrame) -> go.Figure:
    tier_order = ["Bronze", "Silver", "Gold", "Platinum"]
    tier_colors = {
        "Bronze": "#CD7F32",
        "Silver": "#C0C0C0",
        "Gold": "#FFD700",
        "Platinum": "#E8E8FF",
    }
    ct = df.groupby(["segment_name", "investment_tier"]).size().reset_index(name="count")
    ct["pct"] = ct.groupby("segment_name")["count"].transform(lambda x: x / x.sum() * 100)
    fig = go.Figure()
    for tier in tier_order:
        sub = ct[ct["investment_tier"] == tier]
        if sub.empty:
            continue
        fig.add_trace(
            go.Bar(
                name=tier,
                x=sub["segment_name"],
                y=sub["pct"],
                marker_color=tier_colors[tier],
                hovertemplate=f"<b>{tier}</b><br>%{{x}}: %{{y:.1f}}%<extra></extra>",
            )
        )
    fig.update_layout(
        **_layout(
            barmode="stack",
            title="Investment Tier Mix by Segment (%)",
            xaxis_title="Segment",
            yaxis_title="Proportion (%)",
        )
    )
    return fig


def intent_proba_histogram(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for seg, color in SEGMENT_COLORS.items():
        sub = df[df["segment_name"] == seg]["intent_proba_cal"].dropna()
        if sub.empty:
            continue
        fig.add_trace(
            go.Histogram(
                x=sub,
                name=seg,
                opacity=0.7,
                marker_color=color,
                xbins=dict(size=0.05),
                hovertemplate=f"<b>{seg}</b><br>Prob: %{{x:.2f}}<br>Count: %{{y}}<extra></extra>",
            )
        )
    fig.add_vline(
        x=0.5, line_dash="dash", line_color="#F85149", annotation_text="Decision Boundary (0.5)"
    )
    fig.update_layout(
        **_layout(
            barmode="overlay",
            title="Investment Intent Probability Distribution",
            xaxis_title="Calibrated Probability",
            yaxis_title="Buyer Count",
        )
    )
    return fig


def rfm_segment_bar(df: pd.DataFrame) -> go.Figure:
    rfm_counts = df["rfm_segment"].value_counts().reset_index()
    rfm_counts.columns = ["rfm_segment", "count"]
    rfm_colors = {
        "Champions": "#2D6A4F",
        "Loyal Customers": "#1D3557",
        "Recent Customers": "#457B9D",
        "Repeat Buyers": "#F4A261",
        "High Spenders": "#FFD700",
        "Potential": "#888888",
        "At Risk": "#E63946",
    }
    colors = [rfm_colors.get(r, "#888") for r in rfm_counts["rfm_segment"]]
    fig = go.Figure(
        go.Bar(
            x=rfm_counts["rfm_segment"],
            y=rfm_counts["count"],
            marker=dict(color=colors, line=dict(width=0)),
            text=rfm_counts["count"],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Buyers: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        **_layout(title="RFM Segment Breakdown", xaxis_title="RFM Segment", yaxis_title="Buyers")
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# ML / Model charts
# ─────────────────────────────────────────────────────────────────────────────
def feature_importance_bar(fi_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    df = fi_df.head(top_n).sort_values("importance", ascending=True)
    colors = ["#2D6A4F" if v > 0 else "#888" for v in df["importance"]]
    fig = go.Figure(
        go.Bar(
            y=df["feature"],
            x=df["importance"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.4f}" for v in df["importance"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_layout(
            title=f"Feature Importance (Top {top_n})",
            xaxis_title="Permutation Importance",
            yaxis_title="",
        )
    )
    return fig


def optuna_history(trials_df: pd.DataFrame) -> go.Figure:
    df = trials_df.copy()
    # Try to find the AUC column
    value_col = None
    for c in ["value", "values_0", "user_attrs_value"]:
        if c in df.columns:
            value_col = c
            break
    if value_col is None:
        # pick first numeric after 'number'
        nums = df.select_dtypes(include="number").columns.tolist()
        value_col = nums[1] if len(nums) > 1 else nums[0]

    df = df.dropna(subset=[value_col])
    best = [df[value_col].iloc[: i + 1].max() for i in range(len(df))]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            y=df[value_col],
            mode="markers",
            name="Trial AUC",
            marker=dict(color="#A8DADC", size=5, opacity=0.6),
            hovertemplate="Trial %{x}: AUC=%{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            y=best,
            mode="lines",
            name="Best so far",
            line=dict(color="#E63946", width=2.5),
            hovertemplate="Best AUC=%{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_layout(
            title="Optuna HPO Optimisation History",
            xaxis_title="Trial",
            yaxis_title="Validation AUC",
        )
    )
    return fig


def shap_importance_bar(shap_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    df = shap_df.head(top_n).sort_values("mean_abs_shap", ascending=True)
    fig = go.Figure(
        go.Bar(
            y=df["feature"],
            x=df["mean_abs_shap"],
            orientation="h",
            marker=dict(
                color=df["mean_abs_shap"],
                colorscale=[[0, "#1D3557"], [1, "#2D6A4F"]],
                showscale=False,
                line=dict(width=0),
            ),
            text=[f"{v:.4f}" for v in df["mean_abs_shap"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_layout(
            title=f"SHAP Feature Importance (Top {top_n})",
            xaxis_title="Mean |SHAP Value|",
            yaxis_title="",
        )
    )
    return fig


def shap_dependence_scatter(dep_df: pd.DataFrame, feature: str) -> go.Figure:
    sub = dep_df[dep_df["feature"] == feature]
    if sub.empty:
        return go.Figure()
    fig = go.Figure(
        go.Scatter(
            x=sub["feature_value"],
            y=sub["shap_value"],
            mode="markers",
            marker=dict(
                color=sub["shap_value"],
                colorscale="RdBu",
                cmid=0,
                size=5,
                opacity=0.6,
                colorbar=dict(title="SHAP value"),
            ),
            hovertemplate=f"<b>{feature}</b><br>Value: %{{x:.3f}}<br>SHAP: %{{y:.3f}}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#888")
    fig.update_layout(
        **_layout(
            title=f"SHAP Dependence — {feature}",
            xaxis_title=feature,
            yaxis_title="SHAP Value",
        )
    )
    return fig


def shap_waterfall(drivers_df: pd.DataFrame) -> go.Figure:
    """Waterfall-style top drivers chart."""
    df = drivers_df.head(10).sort_values("mean_abs_shap", ascending=False).copy()
    df["color_pos"] = df["direction"].str.contains("Increases")
    colors = ["#2D6A4F" if v else "#E63946" for v in df["color_pos"]]
    fig = go.Figure(
        go.Bar(
            x=df["feature"],
            y=df["mean_abs_shap"],
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.4f}" for v in df["mean_abs_shap"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>|SHAP|: %{y:.4f}<br>%{customdata}<extra></extra>",
            customdata=df["direction"],
        )
    )
    fig.update_layout(
        **_layout(
            title="Top Investment Propensity Drivers",
            xaxis_title="Feature",
            yaxis_title="Mean |SHAP Value|",
            xaxis_tickangle=-30,
        )
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Distribution charts
# ─────────────────────────────────────────────────────────────────────────────
def distribution_bar(
    df: pd.DataFrame, x_col: str, y_col: str, title: str, color: str = "#58A6FF"
) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=df[x_col],
            y=df[y_col],
            marker=dict(color=color, line=dict(width=0)),
            text=df[y_col],
            textposition="outside",
            hovertemplate=f"<b>%{{x}}</b><br>Count: %{{y:,}}<extra></extra>",
        )
    )
    fig.update_layout(**_layout(title=title, xaxis_title=x_col, yaxis_title="Buyers"))
    return fig


def scatter_matrix(df: pd.DataFrame, dimensions: list[str], color_col: str) -> go.Figure:
    color_map = {s: c for s, c in SEGMENT_COLORS.items() if s in df[color_col].unique()}
    fig = px.scatter_matrix(
        df.sample(min(500, len(df)), random_state=42),
        dimensions=dimensions,
        color=color_col,
        color_discrete_map=color_map,
        opacity=0.6,
        template=PLOTLY_TEMPLATE,
    )
    fig.update_traces(diagonal_visible=False, marker=dict(size=3))
    fig.update_layout(**_layout(title="Feature Scatter Matrix"))
    return fig


def loan_vs_investment_bubble(seg_df: pd.DataFrame) -> go.Figure:
    """Bubble: loan_rate vs investment_rate, size = buyer count."""
    fig = go.Figure()
    for _, row in seg_df.iterrows():
        seg = row.get("segment_name", "")
        fig.add_trace(
            go.Scatter(
                x=[row.get("loan_pct", row.get("loan_rate", 0))],
                y=[row.get("invest_pct", row.get("investment_rate", 0))],
                mode="markers+text",
                marker=dict(
                    size=[max(row.get("count", 50) / 10, 15)],
                    color=SEGMENT_COLORS.get(seg, "#888"),
                    line=dict(width=2, color="#0D1117"),
                    opacity=0.85,
                    sizemode="area",
                ),
                text=[seg],
                textposition="top center",
                name=seg,
                hovertemplate=(
                    f"<b>{seg}</b><br>"
                    "Loan Rate: %{x:.1f}%<br>"
                    "Investment Rate: %{y:.1f}%<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        **_layout(
            title="Loan Rate vs Investment Rate by Segment",
            xaxis_title="Loan Rate (%)",
            yaxis_title="Investment Rate (%)",
            showlegend=False,
        )
    )
    return fig


# """
# components/charts.py
# ====================
# Centralised Plotly chart factories.
# All charts share a consistent dark theme and return go.Figure objects.
# """

# import numpy as np
# import pandas as pd
# import plotly.express as px
# import plotly.graph_objects as go
# from plotly.subplots import make_subplots

# from src.config.settings import (
#     PLOTLY_LAYOUT,
#     PLOTLY_TEMPLATE,
#     SEGMENT_COLORS,
#     BRAND_BG,
#     BRAND_CARD,
#     BRAND_FG,
#     BRAND_BORDER,
# )


# # ─── shared layout merger ────────────────────────────────────────────────────
# def _layout(**overrides) -> dict:
#     base = dict(PLOTLY_LAYOUT)
#     base.update(overrides)
#     return base


# def hex_to_rgba(hex_color: str, alpha: float) -> str:
#     hex_color = hex_color.lstrip("#")
#     if len(hex_color) == 6:
#         r, g, b = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
#         return f"rgba({r},{g},{b},{alpha})"
#     return hex_color


# # ─────────────────────────────────────────────────────────────────────────────
# # Segment charts
# # ─────────────────────────────────────────────────────────────────────────────
# def segment_donut(seg_df: pd.DataFrame) -> go.Figure:
#     """Donut chart of segment distribution."""
#     seg = seg_df.copy()
#     # expect columns: segment_name, count
#     colors = [SEGMENT_COLORS.get(s, "#888") for s in seg["segment_name"]]
#     fig = go.Figure(
#         go.Pie(
#             labels=seg["segment_name"],
#             values=seg["count"],
#             hole=0.62,
#             marker=dict(colors=colors, line=dict(color=BRAND_BG, width=3)),
#             textfont=dict(color=BRAND_FG, size=12),
#             hovertemplate="<b>%{label}</b><br>Buyers: %{value:,}<br>Share: %{percent}<extra></extra>",
#         )
#     )
#     fig.update_layout(
#         **_layout(
#             title="Segment Distribution",
#             showlegend=True,
#             legend=dict(orientation="v", x=1.02, y=0.5),
#         ),
#         annotations=[
#             dict(text="Segments", x=0.5, y=0.5, showarrow=False, font=dict(size=14, color=BRAND_FG))
#         ],
#     )
#     return fig


# def segment_revenue_bar(seg_df: pd.DataFrame) -> go.Figure:
#     """Horizontal bar chart: revenue by segment."""
#     seg = seg_df.sort_values("total_revenue")
#     colors = [SEGMENT_COLORS.get(s, "#888") for s in seg["segment_name"]]
#     fig = go.Figure(
#         go.Bar(
#             y=seg["segment_name"],
#             x=seg["total_revenue"],
#             orientation="h",
#             marker=dict(color=colors, line=dict(width=0)),
#             text=[f"${v/1e6:.1f}M" for v in seg["total_revenue"]],
#             textposition="outside",
#             hovertemplate="<b>%{y}</b><br>Revenue: $%{x:,.0f}<extra></extra>",
#         )
#     )
#     fig.update_layout(
#         **_layout(
#             title="Revenue by Segment",
#             xaxis_title="Total Revenue (USD)",
#             yaxis_title="",
#             xaxis_tickprefix="$",
#         )
#     )
#     return fig


# def segment_heatmap(heatmap_df: pd.DataFrame) -> go.Figure:
#     """Z-score heatmap of segment × feature profiles."""
#     df = heatmap_df.copy()
#     # Check for correct column name
#     seg_col = "segment_name" if "segment_name" in df.columns else "segment"
#     segs = df[seg_col].tolist()
#     feats = [c for c in df.columns if c != seg_col]
#     z = df[feats].values
#     fig = go.Figure(
#         go.Heatmap(
#             z=z,
#             x=feats,
#             y=segs,
#             colorscale="RdBu",
#             zmid=0,
#             text=np.round(z, 2),
#             texttemplate="%{text}",
#             hovertemplate="<b>%{y}</b><br>%{x}: %{z:.2f}<extra></extra>",
#             colorbar=dict(title="Z-score"),
#         )
#     )
#     fig.update_layout(**_layout(title="Segment Profile Heatmap (Z-Score Normalised)"))
#     return fig


# def radar_chart(radar_df: pd.DataFrame) -> go.Figure:
#     """Multi-segment radar/spider chart."""
#     df = radar_df.copy()
#     # Check for correct column name (CSV uses 'segment', not 'segment_name')
#     seg_col = "segment_name" if "segment_name" in df.columns else "segment"
#     feat_cols = [c for c in df.columns if c != seg_col]
#     labels = feat_cols + [feat_cols[0]]
#     fig = go.Figure()
#     for _, row in df.iterrows():
#         seg = row[seg_col]  # ✅ Use detected column
#         vals = [row[c] for c in feat_cols] + [row[feat_cols[0]]]
#         color = SEGMENT_COLORS.get(seg, "#888")
#         fig.add_trace(
#             go.Scatterpolar(
#                 r=vals,
#                 theta=labels,
#                 name=seg,
#                 line=dict(color=color, width=2),
#                 fill="toself",
#                 fillcolor=hex_to_rgba(color, 0.13),
#                 hovertemplate=f"<b>{seg}</b><br>%{{theta}}: %{{r:.3f}}<extra></extra>",
#             )
#         )
#     fig.update_layout(
#         **_layout(
#             title="Segment Profile Radar",
#             polar=dict(
#                 bgcolor=BRAND_CARD,
#                 radialaxis=dict(visible=True, range=[0, 1], color=BRAND_FG, gridcolor=BRAND_BORDER),
#                 angularaxis=dict(color=BRAND_FG, gridcolor=BRAND_BORDER),
#             ),
#             showlegend=True,
#         ),
#     )
#     return fig


# # ─────────────────────────────────────────────────────────────────────────────
# # Geographic charts
# # ─────────────────────────────────────────────────────────────────────────────
# def country_choropleth(
#     country_df: pd.DataFrame,
#     color_col: str = "buyer_count",
#     title: str = "Global Buyer Distribution",
# ) -> go.Figure:
#     fig = px.choropleth(
#         country_df,
#         locations="country",
#         locationmode="country names",
#         color=color_col,
#         hover_name="country",
#         hover_data={
#             "buyer_count": ":,",
#             "avg_price": ":,.0f",
#             "avg_inv_score": ":.1f",
#             "invest_pct": ":.1f",
#         },
#         color_continuous_scale="Viridis",
#         template=PLOTLY_TEMPLATE,
#         title=title,
#     )
#     fig.update_layout(
#         **_layout(
#             geo=dict(
#                 bgcolor=BRAND_BG,
#                 lakecolor=BRAND_BG,
#                 showland=True,
#                 landcolor="#1C2128",
#                 showocean=True,
#                 oceancolor=BRAND_BG,
#                 showframe=False,
#                 showcountries=True,
#                 countrycolor=BRAND_BORDER,
#             ),
#         ),
#     )
#     return fig


# def country_bar(country_df: pd.DataFrame, x_col: str, title: str) -> go.Figure:
#     df = country_df.sort_values(x_col, ascending=True)
#     fig = go.Figure(
#         go.Bar(
#             y=df["country"],
#             x=df[x_col],
#             orientation="h",
#             marker=dict(
#                 color=df[x_col],
#                 colorscale="Viridis",
#                 showscale=False,
#                 line=dict(width=0),
#             ),
#             hovertemplate=f"<b>%{{y}}</b><br>{x_col}: %{{x:,.1f}}<extra></extra>",
#         )
#     )
#     fig.update_layout(**_layout(title=title, yaxis_title="", margin=dict(l=100, r=20, t=40, b=20)))
#     return fig


# def country_segment_stacked(cs_df: pd.DataFrame) -> go.Figure:
#     # Calculate percentages by country
#     df = cs_df.copy()
#     df["pct"] = df.groupby("country")["count"].transform(lambda x: (x / x.sum()) * 100)

#     fig = go.Figure()
#     for seg, color in SEGMENT_COLORS.items():
#         sub = df[df["segment_name"] == seg]
#         if sub.empty:
#             continue
#         fig.add_trace(
#             go.Bar(
#                 name=seg,
#                 x=sub["country"],
#                 y=sub["pct"],
#                 marker_color=color,
#                 hovertemplate=f"<b>{seg}</b><br>%{{x}}: %{{y:.1f}}%<extra></extra>",
#             )
#         )
#     fig.update_layout(
#         **_layout(
#             barmode="stack",
#             title="Segment Composition by Country (%)",
#             xaxis_title="Country",
#             yaxis_title="Proportion (%)",
#         )
#     )
#     return fig


# # ─────────────────────────────────────────────────────────────────────────────
# # Investment charts
# # ─────────────────────────────────────────────────────────────────────────────
# def investment_score_violin(df: pd.DataFrame) -> go.Figure:
#     fig = go.Figure()
#     for seg, color in SEGMENT_COLORS.items():
#         sub = df[df["segment_name"] == seg]["investment_score"].dropna()
#         if sub.empty:
#             continue
#         fig.add_trace(
#             go.Violin(
#                 y=sub,
#                 name=seg,
#                 line_color=color,
#                 fillcolor=hex_to_rgba(color, 0.2),
#                 box_visible=True,
#                 meanline_visible=True,
#                 hovertemplate=f"<b>{seg}</b><br>Score: %{{y:.1f}}<extra></extra>",
#             )
#         )
#     fig.update_layout(
#         **_layout(
#             title="Investment Score Distribution by Segment", yaxis_title="Investment Score (0–100)"
#         )
#     )
#     return fig


# def investment_tier_bar(df: pd.DataFrame) -> go.Figure:
#     tier_order = ["Bronze", "Silver", "Gold", "Platinum"]
#     tier_colors = {
#         "Bronze": "#CD7F32",
#         "Silver": "#C0C0C0",
#         "Gold": "#FFD700",
#         "Platinum": "#E8E8FF",
#     }
#     ct = df.groupby(["segment_name", "investment_tier"]).size().reset_index(name="count")
#     ct["pct"] = ct.groupby("segment_name")["count"].transform(lambda x: x / x.sum() * 100)
#     fig = go.Figure()
#     for tier in tier_order:
#         sub = ct[ct["investment_tier"] == tier]
#         if sub.empty:
#             continue
#         fig.add_trace(
#             go.Bar(
#                 name=tier,
#                 x=sub["segment_name"],
#                 y=sub["pct"],
#                 marker_color=tier_colors[tier],
#                 hovertemplate=f"<b>{tier}</b><br>%{{x}}: %{{y:.1f}}%<extra></extra>",
#             )
#         )
#     fig.update_layout(
#         **_layout(
#             barmode="stack",
#             title="Investment Tier Mix by Segment (%)",
#             xaxis_title="Segment",
#             yaxis_title="Proportion (%)",
#         )
#     )
#     return fig


# def intent_proba_histogram(df: pd.DataFrame) -> go.Figure:
#     fig = go.Figure()
#     for seg, color in SEGMENT_COLORS.items():
#         sub = df[df["segment_name"] == seg]["intent_proba_cal"].dropna()
#         if sub.empty:
#             continue
#         fig.add_trace(
#             go.Histogram(
#                 x=sub,
#                 name=seg,
#                 opacity=0.7,
#                 marker_color=color,
#                 xbins=dict(size=0.05),
#                 hovertemplate=f"<b>{seg}</b><br>Prob: %{{x:.2f}}<br>Count: %{{y}}<extra></extra>",
#             )
#         )
#     fig.add_vline(
#         x=0.5, line_dash="dash", line_color="#F85149", annotation_text="Decision Boundary (0.5)"
#     )
#     fig.update_layout(
#         **_layout(
#             barmode="overlay",
#             title="Investment Intent Probability Distribution",
#             xaxis_title="Calibrated Probability",
#             yaxis_title="Buyer Count",
#         )
#     )
#     return fig


# def rfm_segment_bar(df: pd.DataFrame) -> go.Figure:
#     rfm_counts = df["rfm_segment"].value_counts().reset_index()
#     rfm_counts.columns = ["rfm_segment", "count"]
#     rfm_colors = {
#         "Champions": "#2D6A4F",
#         "Loyal Customers": "#1D3557",
#         "Recent Customers": "#457B9D",
#         "Repeat Buyers": "#F4A261",
#         "High Spenders": "#FFD700",
#         "Potential": "#888888",
#         "At Risk": "#E63946",
#     }
#     colors = [rfm_colors.get(r, "#888") for r in rfm_counts["rfm_segment"]]
#     fig = go.Figure(
#         go.Bar(
#             x=rfm_counts["rfm_segment"],
#             y=rfm_counts["count"],
#             marker=dict(color=colors, line=dict(width=0)),
#             text=rfm_counts["count"],
#             textposition="outside",
#             hovertemplate="<b>%{x}</b><br>Buyers: %{y:,}<extra></extra>",
#         )
#     )
#     fig.update_layout(
#         **_layout(title="RFM Segment Breakdown", xaxis_title="RFM Segment", yaxis_title="Buyers")
#     )
#     return fig


# # ─────────────────────────────────────────────────────────────────────────────
# # ML / Model charts
# # ─────────────────────────────────────────────────────────────────────────────
# def feature_importance_bar(fi_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
#     df = fi_df.head(top_n).sort_values("importance", ascending=True)
#     colors = ["#2D6A4F" if v > 0 else "#888" for v in df["importance"]]
#     fig = go.Figure(
#         go.Bar(
#             y=df["feature"],
#             x=df["importance"],
#             orientation="h",
#             marker=dict(color=colors, line=dict(width=0)),
#             text=[f"{v:.4f}" for v in df["importance"]],
#             textposition="outside",
#             hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
#         )
#     )
#     fig.update_layout(
#         **_layout(
#             title=f"Feature Importance (Top {top_n})",
#             xaxis_title="Permutation Importance",
#             yaxis_title="",
#         )
#     )
#     return fig


# def optuna_history(trials_df: pd.DataFrame) -> go.Figure:
#     df = trials_df.copy()
#     # Try to find the AUC column
#     value_col = None
#     for c in ["value", "values_0", "user_attrs_value"]:
#         if c in df.columns:
#             value_col = c
#             break
#     if value_col is None:
#         # pick first numeric after 'number'
#         nums = df.select_dtypes(include="number").columns.tolist()
#         value_col = nums[1] if len(nums) > 1 else nums[0]

#     df = df.dropna(subset=[value_col])
#     best = [df[value_col].iloc[: i + 1].max() for i in range(len(df))]

#     fig = go.Figure()
#     fig.add_trace(
#         go.Scatter(
#             y=df[value_col],
#             mode="markers",
#             name="Trial AUC",
#             marker=dict(color="#A8DADC", size=5, opacity=0.6),
#             hovertemplate="Trial %{x}: AUC=%{y:.4f}<extra></extra>",
#         )
#     )
#     fig.add_trace(
#         go.Scatter(
#             y=best,
#             mode="lines",
#             name="Best so far",
#             line=dict(color="#E63946", width=2.5),
#             hovertemplate="Best AUC=%{y:.4f}<extra></extra>",
#         )
#     )
#     fig.update_layout(
#         **_layout(
#             title="Optuna HPO Optimisation History",
#             xaxis_title="Trial",
#             yaxis_title="Validation AUC",
#         )
#     )
#     return fig


# def shap_importance_bar(shap_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
#     df = shap_df.head(top_n).sort_values("mean_abs_shap", ascending=True)
#     fig = go.Figure(
#         go.Bar(
#             y=df["feature"],
#             x=df["mean_abs_shap"],
#             orientation="h",
#             marker=dict(
#                 color=df["mean_abs_shap"],
#                 colorscale=[[0, "#1D3557"], [1, "#2D6A4F"]],
#                 showscale=False,
#                 line=dict(width=0),
#             ),
#             text=[f"{v:.4f}" for v in df["mean_abs_shap"]],
#             textposition="outside",
#             hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
#         )
#     )
#     fig.update_layout(
#         **_layout(
#             title=f"SHAP Feature Importance (Top {top_n})",
#             xaxis_title="Mean |SHAP Value|",
#             yaxis_title="",
#         )
#     )
#     return fig


# def shap_dependence_scatter(dep_df: pd.DataFrame, feature: str) -> go.Figure:
#     sub = dep_df[dep_df["feature"] == feature]
#     if sub.empty:
#         return go.Figure()
#     fig = go.Figure(
#         go.Scatter(
#             x=sub["feature_value"],
#             y=sub["shap_value"],
#             mode="markers",
#             marker=dict(
#                 color=sub["shap_value"],
#                 colorscale="RdBu",
#                 cmid=0,
#                 size=5,
#                 opacity=0.6,
#                 colorbar=dict(title="SHAP value"),
#             ),
#             hovertemplate=f"<b>{feature}</b><br>Value: %{{x:.3f}}<br>SHAP: %{{y:.3f}}<extra></extra>",
#         )
#     )
#     fig.add_hline(y=0, line_dash="dash", line_color="#888")
#     fig.update_layout(
#         **_layout(
#             title=f"SHAP Dependence — {feature}",
#             xaxis_title=feature,
#             yaxis_title="SHAP Value",
#         )
#     )
#     return fig


# def shap_waterfall(drivers_df: pd.DataFrame) -> go.Figure:
#     """Waterfall-style top drivers chart."""
#     df = drivers_df.head(10).sort_values("mean_abs_shap", ascending=False).copy()
#     df["color_pos"] = df["direction"].str.contains("Increases")
#     colors = ["#2D6A4F" if v else "#E63946" for v in df["color_pos"]]
#     fig = go.Figure(
#         go.Bar(
#             x=df["feature"],
#             y=df["mean_abs_shap"],
#             marker=dict(color=colors, line=dict(width=0)),
#             text=[f"{v:.4f}" for v in df["mean_abs_shap"]],
#             textposition="outside",
#             hovertemplate="<b>%{x}</b><br>|SHAP|: %{y:.4f}<br>%{customdata}<extra></extra>",
#             customdata=df["direction"],
#         )
#     )
#     fig.update_layout(
#         **_layout(
#             title="Top Investment Propensity Drivers",
#             xaxis_title="Feature",
#             yaxis_title="Mean |SHAP Value|",
#             xaxis_tickangle=-30,
#         )
#     )
#     return fig


# # ─────────────────────────────────────────────────────────────────────────────
# # Distribution charts
# # ─────────────────────────────────────────────────────────────────────────────
# def distribution_bar(
#     df: pd.DataFrame, x_col: str, y_col: str, title: str, color: str = "#58A6FF"
# ) -> go.Figure:
#     fig = go.Figure(
#         go.Bar(
#             x=df[x_col],
#             y=df[y_col],
#             marker=dict(color=color, line=dict(width=0)),
#             text=df[y_col],
#             textposition="outside",
#             hovertemplate=f"<b>%{{x}}</b><br>Count: %{{y:,}}<extra></extra>",
#         )
#     )
#     fig.update_layout(**_layout(title=title, xaxis_title=x_col, yaxis_title="Buyers"))
#     return fig


# def scatter_matrix(df: pd.DataFrame, dimensions: list[str], color_col: str) -> go.Figure:
#     color_map = {s: c for s, c in SEGMENT_COLORS.items() if s in df[color_col].unique()}
#     fig = px.scatter_matrix(
#         df.sample(min(500, len(df)), random_state=42),
#         dimensions=dimensions,
#         color=color_col,
#         color_discrete_map=color_map,
#         opacity=0.6,
#         template=PLOTLY_TEMPLATE,
#     )
#     fig.update_traces(diagonal_visible=False, marker=dict(size=3))
#     fig.update_layout(**_layout(title="Feature Scatter Matrix"))
#     return fig


# def loan_vs_investment_bubble(seg_df: pd.DataFrame) -> go.Figure:
#     """Bubble: loan_rate vs investment_rate, size = buyer count."""
#     fig = go.Figure()
#     for _, row in seg_df.iterrows():
#         seg = row.get("segment_name", "")
#         fig.add_trace(
#             go.Scatter(
#                 x=[row.get("loan_pct", row.get("loan_rate", 0))],
#                 y=[row.get("invest_pct", row.get("investment_rate", 0))],
#                 mode="markers+text",
#                 marker=dict(
#                     size=[max(row.get("count", 50) / 10, 15)],
#                     color=SEGMENT_COLORS.get(seg, "#888"),
#                     line=dict(width=2, color="#0D1117"),
#                     opacity=0.85,
#                     sizemode="area",
#                 ),
#                 text=[seg],
#                 textposition="top center",
#                 name=seg,
#                 hovertemplate=(
#                     f"<b>{seg}</b><br>"
#                     "Loan Rate: %{x:.1f}%<br>"
#                     "Investment Rate: %{y:.1f}%<extra></extra>"
#                 ),
#             )
#         )
#     fig.update_layout(
#         **_layout(
#             title="Loan Rate vs Investment Rate by Segment",
#             xaxis_title="Loan Rate (%)",
#             yaxis_title="Investment Rate (%)",
#             showlegend=False,
#         )
#     )
#     return fig
