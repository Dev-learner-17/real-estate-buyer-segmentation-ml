import sys
from pathlib import Path
from fastapi import APIRouter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.serving.schemas import KPIResponse
from src.utils.data_loader import load_kpis

router = APIRouter()


@router.get("/kpis", response_model=KPIResponse, tags=["Metrics"])
async def get_kpis():
    """Retrieve global KPIs for the dashboard."""
    data = load_kpis()
    # Add defaults if missing
    return KPIResponse(
        total_revenue=data.get("total_revenue", 0.0),
        total_customers=data.get("total_customers", 0),
        avg_sale_price=data.get("avg_sale_price", 0.0),
        investment_rate=data.get("investment_rate", 0.0),
        loan_rate=data.get("loan_rate", 0.0),
        corporate_rate=data.get("corporate_rate", 0.0),
        countries=data.get("countries", 0),
    )
