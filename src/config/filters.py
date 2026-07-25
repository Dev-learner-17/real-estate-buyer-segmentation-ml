"""
config/filters.py
=================
Enterprise Global Filter Engine.

Single source of truth for all dashboard cross-page filters.
Every page calls:
    from src.config.filters import init_filters, render_global_sidebar, apply_global_filters

Design:
    - st.session_state stores filter state (keys prefixed gf_)
    - render_global_sidebar() renders the full sidebar once per page
    - apply_global_filters(df) applies all active filters to any DataFrame
    - get_filter_badge() returns HTML badge showing active filter count
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from src.config.settings import SEGMENT_COLORS, APP_TITLE, APP_ICON, APP_VERSION, fmt_money

# ── Filter session-state keys ─────────────────────────────────────────────────
_K_INIT = "gf_initialized"
_K_COUNTRIES = "gf_countries"
_K_SEGMENTS = "gf_segments"
_K_TIERS = "gf_tiers"
_K_TYPES = "gf_client_types"
_K_SCORE = "gf_score_range"

_ALL_TIERS = ["Bronze", "Silver", "Gold", "Platinum"]
_ALL_TYPES = ["Loan Buyer", "Cash Buyer", "Corporate"]


# ── Initialization ────────────────────────────────────────────────────────────
def init_filters() -> None:
    """Idempotent: initialize filter keys in session state."""
    if not st.session_state.get(_K_INIT):
        st.session_state[_K_COUNTRIES] = []
        st.session_state[_K_SEGMENTS] = []
        st.session_state[_K_TIERS] = []
        st.session_state[_K_TYPES] = []
        st.session_state[_K_SCORE] = (0, 100)
        st.session_state[_K_INIT] = True


# ── Sidebar renderer ──────────────────────────────────────────────────────────
def render_global_sidebar(df: Optional[pd.DataFrame] = None) -> None:
    """
    Render the complete sidebar: logo + live KPIs + global filters.
    Call once at the top of every page's sidebar block.
    """
    init_filters()
    _css_path = Path(__file__).resolve().parent.parent / "assets" / "style.css"

    with st.sidebar:
        # ── Brand logo ───────────────────────────────────────────────────────
        st.markdown(
            f"""
            <div class="sidebar-logo">
                <div style="font-size:2rem;margin-bottom:4px">🏙️</div>
                <div class="logo-title">PARCL</div>
                <div class="logo-sub">Buyer Intelligence {APP_VERSION}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Live KPI strip ────────────────────────────────────────────────────
        try:
            from src.utils.data_loader import safe_load_json
            from src.config.settings import P_KPI

            kpis = safe_load_json(P_KPI / "executive_kpis.json")
            if kpis:
                st.markdown(
                    f"""
                    <div class="sidebar-kpi-strip">
                        <div class="sidebar-kpi-item">
                            <span class="sidebar-kpi-label">Portfolio</span>
                            <span class="sidebar-kpi-value">{fmt_money(kpis.get('total_revenue',0))}</span>
                        </div>
                        <div class="sidebar-kpi-item">
                            <span class="sidebar-kpi-label">Buyers</span>
                            <span class="sidebar-kpi-value">{kpis.get('total_customers',0):,}</span>
                        </div>
                        <div class="sidebar-kpi-item">
                            <span class="sidebar-kpi-label">Countries</span>
                            <span class="sidebar-kpi-value">{kpis.get('countries',0)}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        except Exception:
            pass

        st.markdown("<hr style='border-color:#30363D;margin:12px 0'>", unsafe_allow_html=True)

        # ── Navigation guide ──────────────────────────────────────────────────
        st.markdown(
            """
            <div class="sidebar-label">📋 Pages</div>
            """,
            unsafe_allow_html=True,
        )
        nav_pages = [
            ("🏛️", "Executive Command"),
            ("🎯", "Buyer Segmentation"),
            ("🌍", "Geographic Intel"),
            ("💰", "Investment Intel"),
            ("🤖", "ML Intelligence"),
            ("🔬", "SHAP Explainability"),
            ("📊", "Data Quality"),
            ("📋", "Recommendations"),
            ("📡", "Model Monitoring"),
            ("🎮", "Scenario Simulator"),
            ("🚀", "AI Strategy Center"),
        ]
        nav_html = "".join(
            f'<div class="nav-item">{icon} <span>{name}</span></div>' for icon, name in nav_pages
        )
        st.markdown(f'<div class="nav-list">{nav_html}</div>', unsafe_allow_html=True)

        st.markdown("<hr style='border-color:#30363D;margin:12px 0'>", unsafe_allow_html=True)

        # ── Global filters ────────────────────────────────────────────────────
        st.markdown(
            '<div class="sidebar-label">🎛️ Global Filters</div>',
            unsafe_allow_html=True,
        )

        if df is not None:
            # Country
            all_countries = (
                sorted(df["country"].dropna().unique().tolist()) if "country" in df.columns else []
            )
            sel_countries = st.multiselect(
                "🌍 Countries",
                options=all_countries,
                default=st.session_state.get(_K_COUNTRIES, []),
                placeholder="All countries",
                key="_gf_widget_countries",
            )
            st.session_state[_K_COUNTRIES] = sel_countries

            # Segment
            all_segments = (
                sorted(df["segment_name"].dropna().unique().tolist())
                if "segment_name" in df.columns
                else list(SEGMENT_COLORS.keys())
            )
            sel_segments = st.multiselect(
                "🎯 Segments",
                options=all_segments,
                default=st.session_state.get(_K_SEGMENTS, []),
                placeholder="All segments",
                key="_gf_widget_segments",
            )
            st.session_state[_K_SEGMENTS] = sel_segments

            # Investment tier
            sel_tiers = st.multiselect(
                "💎 Investment Tier",
                options=_ALL_TIERS,
                default=st.session_state.get(_K_TIERS, []),
                placeholder="All tiers",
                key="_gf_widget_tiers",
            )
            st.session_state[_K_TIERS] = sel_tiers

            # Client type
            sel_types = st.multiselect(
                "👥 Client Type",
                options=_ALL_TYPES,
                default=st.session_state.get(_K_TYPES, []),
                placeholder="All types",
                key="_gf_widget_types",
            )
            st.session_state[_K_TYPES] = sel_types

            # Score range
            score_range = st.slider(
                "📈 Investment Score",
                0,
                100,
                value=st.session_state.get(_K_SCORE, (0, 100)),
                key="_gf_widget_score",
            )
            st.session_state[_K_SCORE] = score_range

        # Active filter count badge
        n_active = _count_active_filters()
        badge_color = "#F85149" if n_active > 0 else "#2EA043"
        badge_text = f"{n_active} active" if n_active else "none"
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;
                align-items:center;margin:8px 0">
                <span style="color:#8B949E;font-size:0.72rem">Filters applied</span>
                <span style="background:{badge_color}22;color:{badge_color};
                    border:1px solid {badge_color}44;border-radius:10px;
                    padding:1px 8px;font-size:0.7rem;font-weight:600">
                    {badge_text}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if n_active > 0:
            if st.button("🔄 Reset All Filters", use_container_width=True, key="_gf_reset"):
                _reset_filters()
                st.rerun()

        st.markdown("<hr style='border-color:#30363D;margin:12px 0'>", unsafe_allow_html=True)

        # ── Footer ────────────────────────────────────────────────────────────
        st.markdown(
            """
            <div style="color:#8B949E;font-size:0.68rem;text-align:center;
                line-height:1.6;padding:4px 0">
                Parcl · Unified Mentor<br>
                Real Estate Intelligence v3.0<br>
                © 2026 Enterprise Analytics
            </div>
            """,
            unsafe_allow_html=True,
        )


# ── Filter application ────────────────────────────────────────────────────────
def apply_global_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all active global filters to df.
    Returns a filtered copy. Safe to call on any page.
    """
    init_filters()
    result = df.copy()

    countries = st.session_state.get(_K_COUNTRIES, [])
    if countries and "country" in result.columns:
        result = result[result["country"].isin(countries)]

    segments = st.session_state.get(_K_SEGMENTS, [])
    if segments and "segment_name" in result.columns:
        result = result[result["segment_name"].isin(segments)]

    tiers = st.session_state.get(_K_TIERS, [])
    if tiers and "investment_tier" in result.columns:
        result = result[result["investment_tier"].isin(tiers)]

    score_range = st.session_state.get(_K_SCORE, (0, 100))
    if "investment_score" in result.columns:
        result = result[
            (result["investment_score"] >= score_range[0])
            & (result["investment_score"] <= score_range[1])
        ]

    client_types = st.session_state.get(_K_TYPES, [])
    if client_types:
        mask = pd.Series(False, index=result.index)
        if "Loan Buyer" in client_types and "loan_flag" in result.columns:
            mask |= (result["loan_flag"] == 1) & (
                result.get("corp_flag", pd.Series(0, index=result.index)) == 0
            )
        if "Cash Buyer" in client_types and "loan_flag" in result.columns:
            mask |= (result["loan_flag"] == 0) & (
                result.get("corp_flag", pd.Series(0, index=result.index)) == 0
            )
        if "Corporate" in client_types and "corp_flag" in result.columns:
            mask |= result["corp_flag"] == 1
        if mask.any():
            result = result[mask]

    return result


# ── Helpers ───────────────────────────────────────────────────────────────────
def _count_active_filters() -> int:
    """Return number of non-default filter conditions active."""
    n = 0
    if st.session_state.get(_K_COUNTRIES):
        n += 1
    if st.session_state.get(_K_SEGMENTS):
        n += 1
    if st.session_state.get(_K_TIERS):
        n += 1
    if st.session_state.get(_K_TYPES):
        n += 1
    if st.session_state.get(_K_SCORE, (0, 100)) != (0, 100):
        n += 1
    return n


def _reset_filters() -> None:
    """Clear all filter state."""
    for key in [_K_COUNTRIES, _K_SEGMENTS, _K_TIERS, _K_TYPES]:
        st.session_state[key] = []
    st.session_state[_K_SCORE] = (0, 100)


def get_filter_summary(total: int, filtered: int) -> str:
    """Return a human-readable filter status string."""
    if filtered == total:
        return f"Showing all **{total:,}** buyers — no filters applied"
    pct = filtered / total * 100
    return f"Showing **{filtered:,}** of {total:,} buyers ({pct:.1f}%) — {_count_active_filters()} filter(s) active"
