"""
Test inference to generate logs for the Model Health Dashboard.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.serving.inference import score_property_price, score_pricing_anomaly, score_client_segment


def run():
    print("Generating Property Price Inferences...")
    for area in [500, 800, 1200, 1500, 2000]:
        input_data = {
            "floor_area_sqft": area,
            "tower_number": 5,
            "unit_number": 10,
            "unit_category": "Apartment",
            "txn_month": 6,
            "txn_year": 2025,
        }
        res = score_property_price(input_data)
        print(f"Area {area}: ${res.get('predicted_price_usd')}")

    print("Generating Pricing Anomaly Inferences...")
    for area in [600, 900, 1100, 1400, 1800]:
        input_data = {
            "floor_area_sqft": area,
            "tower_number": 8,
            "unit_number": 20,
            "unit_category": "Apartment",
            "txn_month": 6,
            "txn_year": 2025,
        }
        res = score_pricing_anomaly(input_data)
        print(f"Area {area}: {res.get('label')}")

    print("Generating Segment Classifier Inferences...")
    for age in [25, 35, 45, 55, 65]:
        input_data = {
            "age": age,
            "satisfaction_score": 8,
            "corp_flag": 0,
            "loan_flag": 1,
            "gender_flag": 1,
            "invest_intent": 1,
            "country": "United States",
            "referral_channel": "Direct",
            "age_group": None,
        }
        res = score_client_segment(input_data)
        print(f"Age {age}: {res.get('predicted_segment_name')}")


if __name__ == "__main__":
    run()
