"""
config/constants.py
===================
App meta constants and formatting utilities.
"""

APP_TITLE       = "Parcl — Real Estate Buyer Intelligence"
APP_ICON        = "🏙️"
APP_VERSION     = "3.0.1" # Enterprise Edition
APP_SUBTITLE    = "Executive Analytics Platform  ·  Powered by ML"
LAYOUT          = "wide"

def fmt_money(v: float, decimals: int = 0) -> str:
    if v >= 1_000_000_000:
        return f"${v/1_000_000_000:.2f}B"
    if v >= 1_000_000:
        return f"${v/1_000_000:.2f}M"
    if v >= 1_000:
        return f"${v/1_000:.1f}K"
    return f"${v:,.{decimals}f}"

def fmt_pct(v: float, decimals: int = 1) -> str:
    return f"{v * 100:.{decimals}f}%" if v <= 1 else f"{v:.{decimals}f}%"

def fmt_num(v: float, decimals: int = 0) -> str:
    return f"{v:,.{decimals}f}"
