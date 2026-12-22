"""LegalEase AI — Stitch Design System Theme & Reusable Visual Helpers.

Palette tokens match `stitch_designs/stitch_legalease_ai_dashboard/legalease_ai_design_system.md`:
- Deep Plum:      #30243D
- Soft Lavender:  #B9A7D6
- Warm Ivory:     #FAF7F2
- Champagne Gold: #D6B77A
- Dark Ink:       #292532
- Pure White:     #FFFFFF
- Pale Lavender:  #EAE2F4
"""

from __future__ import annotations

import streamlit as st

# Design system color constants
DEEP_PLUM = "#30243D"
PLUM_HOVER = "#4F415C"
SOFT_LAVENDER = "#B9A7D6"
PALE_LAVENDER = "#EAE2F4"
WARM_IVORY = "#FAF7F2"
CHAMPAGNE_GOLD = "#D6B77A"
DARK_INK = "#292532"
MUTED_INK = "#5F5E5B"
OUTLINE_SUBTLE = "#E8E0E9"
PURE_WHITE = "#FFFFFF"


def inject_stitch_theme() -> None:
    """Apply restrained Stitch editorial typography and surface polish."""
    st.html(
        """
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Gelasio:wght@500;600;700&family=Lato:wght@400;600;700&family=Red+Hat+Mono:wght@400;500;600&display=swap" rel="stylesheet">
        <style>
          .stApp {
            font-family: "Lato", sans-serif;
            background-color: #FAF7F2;
            color: #292532;
          }
          h1, h2, h3 {
            font-family: "Gelasio", Georgia, serif !important;
            color: #292532;
            letter-spacing: -0.2px;
          }
          code, .stCode, [data-testid="stMetricValue"] {
            font-family: "Red Hat Mono", monospace;
          }
          /* Sidebar refined plum editorial look */
          section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #30243D 0%, #3A2C4A 100%);
            border-right: 1px solid #4F415C;
          }
          section[data-testid="stSidebar"] h1,
          section[data-testid="stSidebar"] h2,
          section[data-testid="stSidebar"] h3,
          section[data-testid="stSidebar"] p,
          section[data-testid="stSidebar"] span,
          section[data-testid="stSidebar"] label {
            color: #FAF7F2;
          }
          section[data-testid="stSidebar"] .stCaption {
            color: #D7CCE6 !important;
          }
          /* Navigation group label styling */
          .le-nav-group {
            font-family: "Lato", sans-serif;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.9px;
            text-transform: uppercase;
            color: #D6B77A;
            margin: 14px 0 4px 2px;
          }
          /* Active matter badge card inside sidebar */
          .le-matter-card {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(214, 183, 122, 0.35);
            border-radius: 10px;
            padding: 12px 14px;
            margin: 8px 0 12px 0;
          }
          .le-matter-label {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.6px;
            text-transform: uppercase;
            color: #D6B77A;
            margin-bottom: 3px;
          }
          .le-matter-title {
            font-size: 14px;
            font-weight: 700;
            color: #FFFFFF;
            word-break: break-word;
          }
          .le-matter-sub {
            font-size: 12px;
            color: #D7CCE6;
            margin-top: 2px;
          }
          /* Lexora AI flagship hero card on Overview */
          .le-lexora-hero {
            background: linear-gradient(135deg, #30243D 0%, #443356 100%);
            border: 1px solid #4F415C;
            border-radius: 14px;
            padding: 20px 22px;
            color: #FAF7F2;
            margin-bottom: 10px;
            box-shadow: 0 4px 16px rgba(48, 36, 61, 0.10);
          }
          .le-lexora-hero-title {
            font-family: "Gelasio", Georgia, serif;
            font-size: 22px;
            font-weight: 600;
            color: #FFFFFF;
            margin: 0;
          }
          .le-lexora-hero-sub {
            font-size: 13px;
            color: #EAE2F4;
            margin: 4px 0 10px 0;
          }
          .le-gold-pill {
            display: inline-block;
            background: rgba(214, 183, 122, 0.22);
            border: 1px solid #D6B77A;
            color: #F7E9C8;
            border-radius: 9999px;
            padding: 2px 10px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.3px;
            margin-bottom: 8px;
          }
          /* Pale lavender citation card */
          .le-citation-box {
            background: #EAE2F4;
            border-left: 3px solid #D6B77A;
            border-radius: 8px;
            padding: 10px 14px;
            margin: 6px 0;
            color: #292532;
            font-size: 13px;
          }
          .le-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E8E0E9;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 2px 10px rgba(48, 36, 61, 0.04);
          }
          .le-kpi-label {
            font-size: 12px;
            font-weight: 600;
            color: #5F5E5B;
            margin-bottom: 6px;
          }
          .le-kpi-value {
            font-family: "Gelasio", Georgia, serif;
            font-size: 28px;
            font-weight: 600;
            color: #292532;
            line-height: 1.1;
          }
          .le-kpi-sub {
            font-size: 12px;
            color: #5F5E5B;
            margin-top: 6px;
          }
          /* Keep bordered containers crisp white */
          [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-color: #E8E0E9 !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 10px rgba(48, 36, 61, 0.04);
          }
          /* Sidebar button polish — active state driven strictly by current page (kind="primary") */
          section[data-testid="stSidebar"] .stButton button {
            text-align: left;
            justify-content: flex-start;
            border-radius: 8px;
            font-weight: 600;
            font-size: 13px;
          }
          section[data-testid="stSidebar"] .stButton button[kind="secondary"],
          section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-secondary"] {
            background: rgba(255, 255, 255, 0.06) !important;
            color: #FAF7F2 !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
          }
          section[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover,
          section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-secondary"]:hover {
            background: rgba(185, 167, 214, 0.18) !important;
            color: #FFFFFF !important;
          }
          section[data-testid="stSidebar"] .stButton button[kind="primary"],
          section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] {
            background: #B9A7D6 !important;
            color: #22143A !important;
            border: 1px solid #D6B77A !important;
            font-weight: 700 !important;
          }
          section[data-testid="stSidebar"] .stButton button[kind="primary"] *,
          section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] * {
            color: #22143A !important;
          }
          /* Keep subtle Champagne Gold border accent on flagship Lexora AI button */
          .st-key-nav_lexora button {
            border: 1px solid #D6B77A !important;
          }
        </style>
        """
    )


def render_page_header(kicker: str, title: str, subtitle: str = "") -> None:
    """Render a calm editorial Stitch-style page header."""
    st.caption(kicker)
    st.title(title)
    if subtitle:
        st.markdown(f"<span style='color:#5F5E5B;font-size:14px'>{subtitle}</span>", unsafe_allow_html=True)
    st.write("")


def render_kpi_card(label: str, value: str | int, subtext: str) -> None:
    """Render a pure-white elevated KPI card matching the Stitch Overview screen."""
    st.html(
        f"""
        <div class="le-kpi-card">
          <div class="le-kpi-label">{label}</div>
          <div class="le-kpi-value">{value}</div>
          <div class="le-kpi-sub">{subtext}</div>
        </div>
        """
    )
