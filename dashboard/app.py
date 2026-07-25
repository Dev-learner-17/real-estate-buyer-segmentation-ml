"""
app.py
======
Global Entry Point for Parcl Dashboard.
"""

from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_DASHBOARD = Path(__file__).resolve().parent
if str(_DASHBOARD) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD))

from src.config.settings import APP_TITLE, APP_ICON, LAYOUT, BRAND_BG, BRAND_CARD, APP_VERSION

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=LAYOUT,
    initial_sidebar_state="expanded",
)


def main():
    # Direct access: immediately redirect to the Command Center page
    st.switch_page("pages/01_🏛️_Executive_Command_Center.py")


if __name__ == "__main__":
    main()
