"""Quick verification script for dashboard assets."""

import sys

sys.path.insert(0, "dashboard")
sys.path.insert(0, ".")

from src.utils.data_loader import (
    load_kpis,
    load_segment_summary,
    load_full_dataset,
    load_executive_insights,
    load_executive_story,
    load_data_quality,
    load_model_a_metrics,
    load_model_b_metrics,
    load_model_c_metrics,
    load_shap_importance,
    load_country_summary,
    load_cluster_metrics,
)
from src.config.settings import SEGMENT_COLORS

kpis = load_kpis()
seg = load_segment_summary()
df = load_full_dataset()
ci = load_executive_insights()
dq = load_data_quality()
ma = load_model_a_metrics()
mb = load_model_b_metrics()
mc = load_model_c_metrics()
shap_i = load_shap_importance()
country = load_country_summary()

# Critical assertions
assert "total_revenue" in kpis, f"Missing total_revenue in kpis: {list(kpis.keys())}"
assert "total_customers" in kpis
assert "segment_name" in seg.columns, f"Missing segment_name in seg: {list(seg.columns)}"
assert "avg_inv_score" in seg.columns, f"Missing avg_inv_score in seg: {list(seg.columns)}"
assert "total_revenue" in seg.columns
assert "segment_name" in df.columns
assert "country" in df.columns
assert len(dq.get("datasets", {})) > 0, "data_quality has no datasets"
assert not shap_i.empty, "shap_importance empty"
assert len(shap_i) > 1, f"shap only {len(shap_i)} rows"
assert "country" in country.columns

print("ALL ASSERTIONS PASSED")
print(f"  KPI total_revenue: ${kpis['total_revenue']:,.0f}")
print(f"  Segments: {list(seg['segment_name'])}")
print(f"  Dataset rows: {len(df)}, cols: {list(df.columns[:5])}...")
print(f"  Data quality datasets: {list(dq['datasets'].keys())}")
print(f"  SHAP features ({len(shap_i)}): {list(shap_i['feature'])}")
print(f"  Model A R2: {ma.get('cv_r2_mean', 'MISSING')}")
print(f"  Model B AUC: {mb.get('cv_auc_mean', 'MISSING')}")
print(f"  Model C F1: {mc.get('cv_f1_weighted_mean', 'MISSING')}")
print(f"  Countries in summary: {len(country)}")
print(f"  SEGMENT_COLORS keys: {list(SEGMENT_COLORS.keys())}")
