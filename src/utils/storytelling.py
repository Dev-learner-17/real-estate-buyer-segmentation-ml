"""
utils/storytelling.py
=====================
Dynamic narrative generation engine.
Generates executive narratives from LIVE data, not static JSON.
All functions accept a filtered DataFrame and return formatted strings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config.settings import SEGMENT_COLORS, fmt_money, fmt_pct, fmt_num


# ─── Market Story ─────────────────────────────────────────────────────────────
def generate_market_story(df: pd.DataFrame, kpis: dict) -> str:
    """Generate top-level market narrative from live KPI data."""
    n = len(df)
    revenue = df["avg_price"].sum() if "avg_price" in df.columns else kpis.get("total_revenue", 0)
    avg_p = df["avg_price"].mean() if "avg_price" in df.columns else kpis.get("avg_sale_price", 0)
    n_ctry = df["country"].nunique() if "country" in df.columns else kpis.get("countries", 0)
    inv_rate = (
        df["investment_pct"].mean()
        if "investment_pct" in df.columns
        else kpis.get("investment_rate", 0)
    )
    loan_rt = df["loan_flag"].mean() if "loan_flag" in df.columns else kpis.get("loan_rate", 0)

    dominant_seg = (
        df.groupby("segment_name")["avg_price"].sum().idxmax()
        if "segment_name" in df.columns and "avg_price" in df.columns
        else kpis.get("top_segment", "Global Investors")
    )
    top_country = (
        df["country"].value_counts().index[0]
        if "country" in df.columns and len(df) > 0
        else kpis.get("top_country", "USA")
    )

    inv_signal = (
        "strong investor appetite"
        if inv_rate > 0.35
        else "moderate investment intent" if inv_rate > 0.20 else "predominantly home-buyer demand"
    )
    loan_signal = (
        "elevated financing dependency"
        if loan_rt > 0.40
        else "balanced cash-to-loan mix" if loan_rt > 0.25 else "predominantly cash transactions"
    )

    return (
        f"Parcl's real estate portfolio spans **{n:,} buyers** across **{n_ctry} markets**, "
        f"representing **{fmt_money(revenue)}** in total transaction value at an average price of "
        f"**{fmt_money(avg_p)}** per unit. The portfolio exhibits **{inv_signal}** ({fmt_pct(inv_rate)} "
        f"investor rate) and **{loan_signal}** ({fmt_pct(loan_rt)} loan penetration). "
        f"**{dominant_seg}** dominates by revenue contribution, and **{top_country}** commands "
        f"the largest buyer concentration."
    )


# ─── Segment Story ────────────────────────────────────────────────────────────
def generate_segment_story(df: pd.DataFrame) -> dict[str, str]:
    """Generate per-segment narrative from live data. Returns {segment_name: narrative}."""
    stories: dict[str, str] = {}
    if "segment_name" not in df.columns:
        return stories

    for seg, grp in df.groupby("segment_name"):
        n = len(grp)
        rev = grp["avg_price"].sum() if "avg_price" in grp.columns else 0
        avg_age = grp["age"].mean() if "age" in grp.columns else None
        loan_rt = grp["loan_flag"].mean() if "loan_flag" in grp.columns else None
        inv_score = grp["investment_score"].mean() if "investment_score" in grp.columns else None
        rfm_avg = grp["rfm_total"].mean() if "rfm_total" in grp.columns else None
        inv_rt = grp["investment_pct"].mean() if "investment_pct" in grp.columns else None

        age_str = f", avg age {avg_age:.0f}" if avg_age is not None else ""
        loan_str = f"{fmt_pct(loan_rt)} loan penetration" if loan_rt is not None else ""
        score_str = f"investment score {inv_score:.1f}/100" if inv_score is not None else ""
        rfm_str = f"RFM score {rfm_avg:.1f}" if rfm_avg is not None else ""
        inv_str = f"{fmt_pct(inv_rt)} investment rate" if inv_rt is not None else ""

        priority = (
            "🔴 High Priority"
            if (inv_score or 0) > 55 or (inv_rt or 0) > 0.40
            else "🟡 Medium Priority" if (inv_score or 0) > 40 else "🟢 Standard"
        )

        stories[seg] = (
            f"{priority} · **{n:,} buyers** · {fmt_money(rev)} revenue{age_str}. "
            f"{score_str}. {loan_str}. {inv_str}. {rfm_str}."
        ).strip(". ")

    return stories


# ─── Risk Story ───────────────────────────────────────────────────────────────
def generate_risk_story(df: pd.DataFrame, model_metrics: dict) -> list[dict]:
    """Generate prioritised risk register from live data and model metrics."""
    risks: list[dict] = []

    # Geographic concentration
    if "country" in df.columns and len(df) > 0:
        top_country = df["country"].value_counts(normalize=True).iloc[0]
        top_name = df["country"].value_counts().index[0]
        if top_country > 0.65:
            risks.append(
                {
                    "severity": "CRITICAL",
                    "category": "Geographic Concentration",
                    "message": (
                        f"**{top_name}** represents **{top_country:.1%}** of all buyers. "
                        "Single-market concentration creates material exposure to local regulatory, "
                        "macroeconomic, and interest rate shocks. Target geographic diversification."
                    ),
                    "score": 9,
                }
            )
        elif top_country > 0.50:
            risks.append(
                {
                    "severity": "HIGH",
                    "category": "Geographic Concentration",
                    "message": (
                        f"**{top_name}** holds **{top_country:.1%}** concentration. "
                        "Moderate single-market risk — monitor for regulatory changes."
                    ),
                    "score": 6,
                }
            )

    # Model discrimination
    r2 = model_metrics.get("r2", 1.0)
    if r2 < 0.70:
        risks.append(
            {
                "severity": "CRITICAL",
                "category": "Model Performance",
                "message": (
                    f"Property Price R² = **{r2:.4f}** is below production minimums. "
                    "Current feature set cannot reliably price properties. "
                    "Data enrichment with macro indicators is critical."
                ),
                "score": 8,
            }
        )
    elif r2 < 0.85:
        risks.append(
            {
                "severity": "HIGH",
                "category": "Model Performance",
                "message": (
                    f"Model R² = **{r2:.4f}** is below premium threshold (0.85). "
                    "Feature engineering or data enrichment recommended before scaling."
                ),
                "score": 6,
            }
        )

    # Loan exposure
    if "loan_flag" in df.columns:
        loan_rt = df["loan_flag"].mean()
        if loan_rt > 0.45:
            risks.append(
                {
                    "severity": "HIGH",
                    "category": "Financing Exposure",
                    "message": (
                        f"Loan penetration at **{loan_rt:.1%}** of portfolio. "
                        "Rising interest rates may compress First-Time Buyer conversion rates "
                        "and increase default risk across mortgage-dependent segments."
                    ),
                    "score": 7,
                }
            )
        elif loan_rt > 0.30:
            risks.append(
                {
                    "severity": "MEDIUM",
                    "category": "Financing Exposure",
                    "message": (
                        f"Loan penetration at **{loan_rt:.1%}**. Monitor rate sensitivity "
                        "for First-Time Buyer segment."
                    ),
                    "score": 4,
                }
            )

    return sorted(risks, key=lambda r: r["score"], reverse=True)


# ─── Growth Story ─────────────────────────────────────────────────────────────
def generate_growth_story(df: pd.DataFrame, seg_df: pd.DataFrame) -> list[dict]:
    """Generate ranked growth opportunities from live data."""
    opps: list[dict] = []

    # High-score low-count segments = under-penetrated
    if "investment_score" in df.columns and "segment_name" in df.columns:
        for seg, grp in df.groupby("segment_name"):
            avg_score = grp["investment_score"].mean()
            n = len(grp)
            if avg_score > 55 and n < 200:
                opps.append(
                    {
                        "type": "Segment Growth",
                        "title": f"Scale {seg}",
                        "impact": "HIGH",
                        "message": (
                            f"**{seg}** has avg investment score **{avg_score:.1f}/100** "
                            f"but only **{n:,} buyers**. Significant under-penetration. "
                            "Premium acquisition campaigns would yield outsized ROI."
                        ),
                        "uplift_pct": min(avg_score / 50 * 100, 200),
                    }
                )

    # Countries with high score but low buyer count
    if "country" in df.columns and "investment_score" in df.columns:
        country_stats = (
            df.groupby("country")
            .agg(
                n=("client_id", "count") if "client_id" in df.columns else ("country", "count"),
                avg_score=("investment_score", "mean"),
            )
            .reset_index()
        )
        for _, row in country_stats.iterrows():
            if row["avg_score"] > 48 and row["n"] < 60:
                opps.append(
                    {
                        "type": "Geographic Expansion",
                        "title": f"Expand in {row['country']}",
                        "impact": "MEDIUM",
                        "message": (
                            f"**{row['country']}** shows avg investment score **{row['avg_score']:.1f}** "
                            f"with only **{int(row['n'])}** buyers. High-quality, under-served market."
                        ),
                        "uplift_pct": 50.0,
                    }
                )

    # Platinum buyers uplift
    if "investment_tier" in df.columns:
        platinum_n = (df["investment_tier"] == "Platinum").sum()
        platinum_pct = platinum_n / max(len(df), 1) * 100
        if platinum_pct < 10:
            opps.append(
                {
                    "type": "Tier Upgrade",
                    "title": "Platinum Tier Expansion",
                    "impact": "MEDIUM",
                    "message": (
                        f"Only **{platinum_n:,} Platinum buyers** ({platinum_pct:.1f}%). "
                        "Structured loyalty and upsell programmes targeting Gold buyers with "
                        "score ≥ 65 could drive tier migration and 25–40% revenue uplift per buyer."
                    ),
                    "uplift_pct": 30.0,
                }
            )

    return sorted(opps, key=lambda o: o["uplift_pct"], reverse=True)[:6]


# ─── Alert narrative ──────────────────────────────────────────────────────────
def generate_alert_narrative(alerts: list[dict]) -> str:
    """Generate a 1-sentence executive headline from the top alert."""
    if not alerts:
        return "✅ No critical alerts. Dashboard health is nominal across all dimensions."
    top = alerts[0]
    sev_map = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}
    icon = sev_map.get(top["severity"], "⚪")
    return f"{icon} **{top['severity']}**: {top['category']} — {top['message'][:120]}…"
