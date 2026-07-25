"""
config/theme.py
===============
Brand palette and Plotly theme definitions.
"""

BRAND_BG   = "#0D1117"
BRAND_FG   = "#E6EDF3"
BRAND_CARD = "#161B22"
BRAND_BORDER = "#30363D"
BRAND_ACCENT = "#58A6FF"

SEGMENT_COLORS = {
    "Global Investors":  "#2D6A4F",
    "First-Time Buyers": "#1D3557",
    "Corporate Buyers":  "#E63946",
    "Luxury Investors":  "#F4A261",
}

SEGMENT_CODES = {
    "Global Investors":  "C1",
    "First-Time Buyers": "C2",
    "Corporate Buyers":  "C3",
    "Luxury Investors":  "C4",
}

INVESTMENT_TIER_COLORS = {
    "Bronze":   "#CD7F32",
    "Silver":   "#C0C0C0",
    "Gold":     "#FFD700",
    "Platinum": "#E8E8FF",
}

PLOTLY_TEMPLATE = "plotly_dark"
PLOTLY_LAYOUT = dict(
    template=PLOTLY_TEMPLATE,
    paper_bgcolor=BRAND_CARD,
    plot_bgcolor=BRAND_CARD,
    font=dict(color=BRAND_FG, family="Inter, system-ui, sans-serif"),
    margin=dict(l=20, r=20, t=40, b=20),
    colorway=list(SEGMENT_COLORS.values()),
)
