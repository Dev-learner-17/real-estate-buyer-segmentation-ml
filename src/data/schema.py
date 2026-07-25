"""
ml/schema.py
============
Pydantic Data Contracts for Parcl Real Estate ML Models

These models define the strict expected inputs for inference.
Used to validate inputs before scoring, preventing garbage-in/garbage-out.
"""

from typing import Literal, Optional
from pydantic import BaseModel, Field

# ─── Model A (Price Prediction) & Model B (Premium Detector) ────────────────

class PropertyInput(BaseModel):
    floor_area_sqft: float = Field(
        ..., gt=100, lt=20000, 
        description="Total floor area in square feet. Must be between 100 and 20,000."
    )
    tower_number: int = Field(
        ..., ge=1, le=50, 
        description="Tower number. Expected between 1 and 50."
    )
    unit_number: int = Field(
        ..., ge=1, le=200,
        description="Unit number. Used to infer vertical position/floor."
    )
    unit_category: Literal["Apartment", "Office", "Retail", "Penthouse"] = Field(
        ..., description="Type of the property unit."
    )
    txn_month: int = Field(
        ..., ge=1, le=12,
        description="Month of the transaction."
    )
    txn_year: int = Field(
        ..., ge=2020, le=2030,
        description="Year of the transaction."
    )


# ─── Model C (Buyer Segment Classifier) ─────────────────────────────────────

class ClientInput(BaseModel):
    age: float = Field(
        ..., ge=18, le=100,
        description="Client's age."
    )
    satisfaction_score: float = Field(
        ..., ge=1, le=5,
        description="Client satisfaction score (1-5)."
    )
    corp_flag: int = Field(
        ..., ge=0, le=1,
        description="1 if corporate client, 0 if individual."
    )
    loan_flag: int = Field(
        ..., ge=0, le=1,
        description="1 if loan applied, 0 otherwise."
    )
    gender_flag: int = Field(
        ..., ge=0, le=1,
        description="1 for Male, 0 for Female/Other."
    )
    invest_intent: int = Field(
        ..., ge=0, le=1,
        description="1 if acquisition purpose is Investment, 0 otherwise."
    )
    country: str = Field(
        ..., min_length=2, max_length=50,
        description="Client's country of origin."
    )
    referral_channel: str = Field(
        ..., min_length=2, max_length=50,
        description="Channel through which the client was referred."
    )
    age_group: Optional[str] = Field(
        default=None,
        description="Optional age group (e.g. '<30', '30-40'). Computed automatically if None."
    )
