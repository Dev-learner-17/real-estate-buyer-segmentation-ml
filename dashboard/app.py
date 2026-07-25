"""
app.py
======
Global Entry Point for Parcl Dashboard.
"""
from __future__ import annotations

import streamlit as st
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
