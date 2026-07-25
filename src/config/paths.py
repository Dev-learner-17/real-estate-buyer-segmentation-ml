"""
config/paths.py
===============
All file and directory paths.
"""
from pathlib import Path
import os

_HERE = Path(__file__).resolve().parent.parent

# Read ASSETS_DIR from env, fallback to default
_ASSETS_ENV = os.environ.get("ASSETS_DIR", "../data_after_running/dashboard_assets")
ASSETS = (_HERE / _ASSETS_ENV).resolve()

P_KPI        = ASSETS / "kpi"
P_DATA       = ASSETS / "data"
P_CLUSTERING = ASSETS / "clustering"
P_ML         = ASSETS / "ml"
P_SHAP       = ASSETS / "shap"
P_GEO        = ASSETS / "geo"
P_INSIGHTS   = ASSETS / "insights"
P_METADATA   = ASSETS / "metadata"
P_EXPORTS    = ASSETS / "exports"
