"""
components/kpi_cards.py
========================
Reusable KPI card renderer using native Streamlit + injected CSS.
"""
import streamlit as st
from src.config.settings import SEGMENT_COLORS


def _delta_arrow(delta: float) -> str:
    if delta > 0:
        return "▲"
    if delta < 0:
        return "▼"
    return "●"


def kpi_card(
    label: str,
    value: str,
    delta: str = "",
    delta_positive: bool = True,
    icon: str = "",
    color: str = "#58A6FF",
    suffix: str = "",
) -> None:
    """Render a single glassmorphism KPI card."""
    delta_color = "#2EA043" if delta_positive else "#F85149"
    delta_html  = (
        f'<div class="kpi-delta" style="color:{delta_color}">'
        f'{_delta_arrow(1 if delta_positive else -1)} {delta}'
        f"</div>"
        if delta else ""
    )
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left:3px solid {color}">
            <div class="kpi-icon">{icon}</div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}{" " + suffix if suffix else ""}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_row(metrics: list[dict]) -> None:
    """
    Render a horizontal row of KPI cards.
    Each dict: {label, value, delta?, delta_positive?, icon?, color?, suffix?}
    """
    cols = st.columns(len(metrics))
    for col, m in zip(cols, metrics):
        with col:
            kpi_card(**m)


def segment_badge(segment_name: str) -> str:
    """Return HTML badge for a segment name."""
    color = SEGMENT_COLORS.get(segment_name, "#888")
    return (
        f'<span style="background:{color}22;color:{color};'
        f'border:1px solid {color};border-radius:4px;'
        f'padding:2px 8px;font-size:0.75rem;font-weight:600;">'
        f"{segment_name}</span>"
    )


def tier_badge(tier: str) -> str:
    """Return HTML badge for an investment tier."""
    colors = {
        "Platinum": "#E8E8FF",
        "Gold":     "#FFD700",
        "Silver":   "#C0C0C0",
        "Bronze":   "#CD7F32",
    }
    color = colors.get(tier, "#888")
    return (
        f'<span style="background:{color}22;color:{color};'
        f'border:1px solid {color};border-radius:4px;'
        f'padding:2px 8px;font-size:0.75rem;font-weight:600;">'
        f"{tier}</span>"
    )


def insight_card(
    title: str,
    body: str,
    card_type: str = "opportunity",   # opportunity | risk | recommendation
    index: int = 1,
) -> None:
    """Render an executive insight card."""
    type_cfg = {
        "opportunity":    {"icon": "💡", "color": "#2EA043", "label": "Opportunity"},
        "risk":           {"icon": "⚠️", "color": "#F85149", "label": "Risk"},
        "recommendation": {"icon": "🎯", "color": "#58A6FF", "label": "Action"},
        "finding":        {"icon": "📌", "color": "#D29922", "label": "Finding"},
    }
    cfg = type_cfg.get(card_type, type_cfg["opportunity"])
    st.markdown(
        f"""
        <div class="insight-card" style="border-left:3px solid {cfg['color']}">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
                <span style="font-size:1.1rem">{cfg['icon']}</span>
                <span style="font-size:0.7rem;text-transform:uppercase;
                    letter-spacing:1px;color:{cfg['color']};font-weight:700">
                    {cfg['label']} {index}
                </span>
            </div>
            <div style="font-size:0.9rem;line-height:1.6;color:#E6EDF3">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
