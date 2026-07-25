"""
config/settings.py
==================
Facade pattern to maintain backward compatibility for existing imports.
"""

from src.config.paths import (
    ASSETS,
    P_KPI,
    P_DATA,
    P_CLUSTERING,
    P_ML,
    P_SHAP,
    P_GEO,
    P_INSIGHTS,
    P_METADATA,
    P_EXPORTS,
)
from src.config.theme import (
    BRAND_BG,
    BRAND_FG,
    BRAND_CARD,
    BRAND_BORDER,
    BRAND_ACCENT,
    SEGMENT_COLORS,
    SEGMENT_CODES,
    INVESTMENT_TIER_COLORS,
    PLOTLY_TEMPLATE,
    PLOTLY_LAYOUT,
)
from src.config.constants import (
    APP_TITLE,
    APP_ICON,
    APP_VERSION,
    APP_SUBTITLE,
    LAYOUT,
    fmt_money,
    fmt_pct,
    fmt_num,
)
