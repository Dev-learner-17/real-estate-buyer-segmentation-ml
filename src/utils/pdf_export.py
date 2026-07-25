"""
utils/pdf_export.py
===================
Executive PDF Report Generator.
Uses fpdf2 to produce a single-click PDF export with:
  - Cover page
  - KPI summary table
  - Segment performance
  - Key insights
  - Risk register
  - Strategic recommendations
"""
from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

import pandas as pd

try:
    from fpdf import FPDF, XPos, YPos
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False


# ── Colour palette ────────────────────────────────────────────────────────────
_BG   = (13,  17,  23)
_CARD = (22,  27,  34)
_ACC  = (88, 166, 255)   # blue accent
_GRN  = (46, 160,  67)
_RED  = (248, 81,  73)
_GLD  = (210,153,  34)
_TEXT = (230, 237, 243)
_GREY = (139,148,158)


class ParcldPDF(FPDF):
    """Custom FPDF subclass with Parcl branding."""

    def header(self) -> None:
        """Page header: gradient bar + title."""
        self.set_fill_color(*_BG)
        self.rect(0, 0, 210, 20, "F")
        self.set_fill_color(*_ACC)
        self.rect(0, 0, 210, 2, "F")
        self.set_y(5)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*_TEXT)
        self.cell(0, 8, "PARCL — REAL ESTATE BUYER INTELLIGENCE  ·  CONFIDENTIAL",
                  align="C")
        self.ln(14)

    def footer(self) -> None:
        """Page footer: page number + timestamp."""
        self.set_y(-15)
        self.set_fill_color(*_BG)
        self.rect(0, self.get_y(), 210, 15, "F")
        self.set_font("Helvetica", "", 7)
        self.set_text_color(*_GREY)
        self.cell(
            0, 10,
            f"Page {self.page_no()} · Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} UTC · CONFIDENTIAL",
            align="C",
        )

    def section_title(self, title: str, color: tuple = _ACC) -> None:
        """Render a section divider."""
        self.set_fill_color(*_CARD)
        self.rect(10, self.get_y(), 190, 8, "F")
        self.set_x(12)
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(*color)
        self.cell(186, 8, title.upper(), align="L")
        self.ln(10)
        self.set_text_color(*_TEXT)

    def kpi_cell(self, label: str, value: str, x: float, y: float, w: float = 45) -> None:
        """Render a single KPI card cell."""
        self.set_xy(x, y)
        self.set_fill_color(*_CARD)
        self.rect(x, y, w, 18, "F")
        self.set_fill_color(*_ACC)
        self.rect(x, y, 2, 18, "F")
        self.set_xy(x + 4, y + 2)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(*_GREY)
        self.cell(w - 4, 5, label.upper())
        self.set_xy(x + 4, y + 8)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*_TEXT)
        self.cell(w - 4, 8, str(value))


def generate_executive_pdf(
    kpis: dict,
    seg_df: pd.DataFrame,
    insights: dict,
    story: dict,
    alerts: list[dict],
    model_metrics: dict,
) -> bytes:
    """
    Generate complete executive PDF report.
    Returns raw bytes suitable for st.download_button.
    """
    if not FPDF_AVAILABLE:
        # Return a simple text fallback
        return _text_fallback(kpis, insights)

    pdf = ParcldPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.set_margins(10, 25, 10)

    # ── Cover page ──────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.set_fill_color(*_BG)
    pdf.rect(0, 0, 210, 297, "F")

    # Accent stripe
    for i, c in enumerate([_GRN, _ACC, _GLD, _RED]):
        pdf.set_fill_color(*c)
        pdf.rect(10 + i * 48, 80, 45, 3, "F")

    pdf.set_xy(10, 90)
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_text_color(*_TEXT)
    pdf.cell(190, 15, "PARCL", align="C")
    pdf.ln(12)
    pdf.set_font("Helvetica", "", 14)
    pdf.set_text_color(*_GREY)
    pdf.cell(190, 10, "Real Estate Buyer Intelligence Platform", align="C")
    pdf.ln(8)
    pdf.cell(190, 10, "Executive Analytics Report  ·  Version 3.0", align="C")
    pdf.ln(24)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(*_ACC)
    pdf.cell(190, 8, datetime.now().strftime("%B %d, %Y"), align="C")
    pdf.ln(8)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*_GREY)
    pdf.cell(190, 6, "CONFIDENTIAL — FOR EXECUTIVE USE ONLY", align="C")

    # Cover stats
    stats = [
        ("Total Portfolio",  f"${kpis.get('total_revenue', 0)/1e6:.1f}M"),
        ("Active Buyers",    f"{kpis.get('total_customers', 0):,}"),
        ("Markets",          str(kpis.get('countries', 0))),
        ("Segments",         str(kpis.get('segments', 0))),
    ]
    y_start = 195
    for i, (label, val) in enumerate(stats):
        x = 10 + i * 48
        pdf.kpi_cell(label, val, x, y_start)

    # ── KPI Page ─────────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.section_title("Portfolio KPIs")

    kpi_rows = [
        ("Total Revenue",       f"${kpis.get('total_revenue', 0)/1e6:.2f}M"),
        ("Avg Sale Price",      f"${kpis.get('avg_sale_price', 0):,.0f}"),
        ("Investment Rate",     f"{kpis.get('investment_rate', 0)*100:.1f}%"),
        ("Loan Penetration",    f"{kpis.get('loan_rate', 0)*100:.1f}%"),
        ("Corporate Rate",      f"{kpis.get('corporate_rate', 0)*100:.1f}%"),
        ("Countries",           str(kpis.get('countries', 0))),
        ("Premium Det. AUC",    f"{model_metrics.get('auc', 0):.4f}"),
        ("Silhouette Score",    f"{kpis.get('silhouette_score', 0):.4f}"),
        ("Top Segment",         kpis.get('top_segment', 'N/A')),
        ("Top Country",         kpis.get('top_country', 'N/A')),
    ]

    pdf.set_fill_color(*_CARD)
    for i, (label, val) in enumerate(kpi_rows):
        y = pdf.get_y()
        pdf.set_fill_color(*_CARD if i % 2 == 0 else _BG)
        pdf.rect(10, y, 190, 8, "F")
        pdf.set_x(14)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*_GREY)
        pdf.cell(100, 8, label)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*_TEXT)
        pdf.cell(80, 8, val)
        pdf.ln(8)

    # ── Segment Page ──────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.section_title("Segment Performance")

    if not seg_df.empty:
        headers = ["Segment", "Buyers", "Revenue ($M)", "Inv Score", "Loan %"]
        col_w   = [60, 25, 35, 30, 30]
        pdf.set_fill_color(*_ACC)
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(255, 255, 255)
        for header, w in zip(headers, col_w):
            pdf.cell(w, 8, header, fill=True, border=0)
        pdf.ln(8)

        for _, row in seg_df.iterrows():
            pdf.set_fill_color(*_CARD)
            pdf.set_font("Helvetica", "", 8)
            pdf.set_text_color(*_TEXT)
            rev_m = row.get("total_revenue", 0) / 1e6
            cells = [
                str(row.get("segment_name", "")),
                f"{int(row.get('count', 0)):,}",
                f"{rev_m:.2f}",
                f"{row.get('avg_inv_score', 0):.1f}",
                f"{row.get('loan_rate', 0):.1f}%",
            ]
            for cell_val, w in zip(cells, col_w):
                pdf.cell(w, 7, cell_val, fill=True, border=0)
            pdf.ln(7)

    # ── Insights Page ─────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.section_title("Executive Insights & Risks")

    # Opportunities
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(*_GRN)
    pdf.cell(0, 8, "TOP OPPORTUNITIES")
    pdf.ln(10)
    for i, opp in enumerate(insights.get("top_opportunities", [])[:3], 1):
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(*_ACC)
        pdf.cell(8, 6, f"{i}.")
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(*_TEXT)
        pdf.multi_cell(180, 6, str(opp))
        pdf.ln(2)

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(*_RED)
    pdf.cell(0, 8, "TOP RISKS")
    pdf.ln(10)
    for i, risk in enumerate(insights.get("top_risks", [])[:3], 1):
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_text_color(*_RED)
        pdf.cell(8, 6, f"{i}.")
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(*_TEXT)
        pdf.multi_cell(180, 6, str(risk))
        pdf.ln(2)

    # ── Alerts Page ───────────────────────────────────────────────────────────
    if alerts:
        pdf.add_page()
        pdf.section_title("Alert Register")

        sev_colors = {
            "CRITICAL": _RED,
            "HIGH":     (230, 130, 50),
            "MEDIUM":   _GLD,
            "LOW":      _GRN,
        }
        for alert in alerts[:8]:
            color = sev_colors.get(alert["severity"], _GREY)
            pdf.set_fill_color(*color)
            pdf.rect(10, pdf.get_y(), 3, 14, "F")
            pdf.set_x(16)
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_text_color(*color)
            pdf.cell(40, 5, f"{alert['severity']} · {alert['category']}")
            pdf.ln(5)
            pdf.set_x(16)
            pdf.set_font("Helvetica", "", 7)
            pdf.set_text_color(*_TEXT)
            pdf.multi_cell(180, 5, str(alert["message"])[:200])
            pdf.set_x(16)
            pdf.set_font("Helvetica", "I", 7)
            pdf.set_text_color(*_GREY)
            pdf.multi_cell(180, 5, f"→ Action: {str(alert['action'])[:180]}")
            pdf.ln(4)

    # ── Recommendations Page ──────────────────────────────────────────────────
    pdf.add_page()
    pdf.section_title("Strategic Recommendations")

    recs = story.get("strategic_recommendations", [])
    for i, rec in enumerate(recs, 1):
        pdf.set_fill_color(*_CARD)
        y = pdf.get_y()
        pdf.rect(10, y, 190, 2, "F")
        pdf.ln(3)
        pdf.set_x(14)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*_ACC)
        pdf.cell(10, 7, f"{i}.")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*_TEXT)
        pdf.multi_cell(176, 7, str(rec))
        pdf.ln(3)

    # ── Return bytes ──────────────────────────────────────────────────────────
    return bytes(pdf.output())


def _text_fallback(kpis: dict, insights: dict) -> bytes:
    """Fallback plain-text report when fpdf2 is unavailable."""
    lines = [
        "PARCL EXECUTIVE REPORT",
        "=" * 50,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "KPIs",
        f"  Total Revenue:     ${kpis.get('total_revenue', 0)/1e6:.2f}M",
        f"  Buyers:            {kpis.get('total_customers', 0):,}",
        f"  Investment Rate:   {kpis.get('investment_rate', 0)*100:.1f}%",
        "",
        "TOP OPPORTUNITIES",
    ]
    for opp in insights.get("top_opportunities", []):
        lines.append(f"  - {opp}")
    lines += ["", "TOP RISKS"]
    for risk in insights.get("top_risks", []):
        lines.append(f"  - {risk}")
    return "\n".join(lines).encode("utf-8")
