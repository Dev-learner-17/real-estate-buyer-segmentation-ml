from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any


class HealthResponse(BaseModel):
    status: str
    version: str


class KPIResponse(BaseModel):
    total_revenue: float
    total_customers: int
    avg_sale_price: float
    investment_rate: float
    loan_rate: float
    corporate_rate: float
    countries: int


class ModelMetricsResponse(BaseModel):
    r2: float
    mae: float
    auc: float
    f1: float
    f1_weighted: float
    Model_Type: str


class AlertResponse(BaseModel):
    severity: str
    category: str
    message: str
    action: str
    icon: str
