"""
utils/wrapper.py
================
Provides safe execution wrappers to prevent application crashes.
"""

import functools
import traceback
import streamlit as st
from src.utils.logger import get_logger

logger = get_logger("wrapper")


def safe_component(fallback_msg="This component failed to load. The issue has been logged."):
    """
    Decorator to wrap Streamlit components/functions.
    If an exception occurs, it logs the error and displays a user-friendly error message,
    allowing the rest of the dashboard to continue rendering.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                err_msg = f"Error in {func.__name__}: {str(e)}"
                logger.error(err_msg)
                logger.debug(traceback.format_exc())
                st.error(fallback_msg)

        return wrapper

    return decorator
