"""
ml/validate_data.py
===================
Pre-training data validation script.
Uses Pydantic and vectorized checks to strictly enforce data schemas and business logic.
Fails immediately if data constraints are violated.
"""

import pandas as pd
from pydantic import BaseModel, Field
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class PropertyRecord(BaseModel):
    sale_price_usd: float = Field(..., gt=0)
    floor_area_sqft: float = Field(..., gt=100)
    tower_number: int = Field(..., ge=1)
    unit_number: int = Field(..., ge=1)
    unit_category: str = Field(...)


class ClientRecord(BaseModel):
    age: int = Field(..., ge=18, le=100)
    satisfaction_score: float = Field(..., ge=1, le=5)
    loan_applied: int = Field(...)
    client_type: str = Field(...)
    country: str = Field(...)


def validate_properties(df: pd.DataFrame) -> None:
    """Validate properties dataset against business rules."""
    errors = []

    # Check nulls
    null_cols = (
        df[["sale_price", "floor_area_sqft", "tower_number", "unit_number", "unit_category"]]
        .isnull()
        .sum()
    )
    if null_cols.any():
        errors.append(
            f"Null values detected in properties.csv: {null_cols[null_cols > 0].to_dict()}"
        )

    # Clean strings if necessary
    if df["sale_price"].dtype == object:
        df["sale_price"] = df["sale_price"].str.replace(r"[\\$,]", "", regex=True).astype(float)

    # Vectorized checks
    if not (df["sale_price"] > 0).all():
        errors.append("Validation failed: sale_price must be > 0")
    if not (df["floor_area_sqft"] > 100).all():
        errors.append("Validation failed: floor_area_sqft must be > 100")
    if not (df["tower_number"] >= 1).all():
        errors.append("Validation failed: tower_number must be >= 1")
    if not (df["unit_number"] >= 1).all():
        errors.append("Validation failed: unit_number must be >= 1")
    if not df["unit_category"].isin(["Apartment", "Office"]).all():
        errors.append("Validation failed: unit_category must be 'Apartment' or 'Office'")

    if errors:
        raise ValueError("\n".join(errors))
    print("properties.csv passed strict validation.")


def validate_clients(df: pd.DataFrame, reference_year: int = 2026):
    """Validate clients dataset against business rules."""
    errors = []

    # Compute age if not present but date_of_birth is
    if "age" not in df.columns and "date_of_birth" in df.columns:
        df["age"] = reference_year - pd.to_datetime(df["date_of_birth"], format="mixed").dt.year

    # Check nulls
    null_cols = (
        df[["age", "satisfaction_score", "loan_applied", "client_type", "country"]].isnull().sum()
    )
    if null_cols.any():
        errors.append(f"Null values detected in clients.csv: {null_cols[null_cols > 0].to_dict()}")

    if not df["age"].between(18, 100).all():
        errors.append("Validation failed: age must be between 18 and 100")
    if not df["satisfaction_score"].between(1, 5).all():
        errors.append("Validation failed: satisfaction_score must be between 1 and 5")
    if not df["loan_applied"].isin([0, 1, "Yes", "No", "0", "1"]).all():
        errors.append("Validation failed: loan_applied must be in [0, 1] (or Yes/No)")
    if df["client_type"].isnull().any():
        errors.append("Validation failed: client_type cannot be null")
    if df["country"].isnull().any():
        errors.append("Validation failed: country cannot be null")

    if errors:
        raise ValueError("\\n".join(errors))
    print("clients.csv passed strict validation.")


def run_validation(clients_path: str, properties_path: str):
    print("Running strict data validation...")
    clients = pd.read_csv(clients_path)
    properties = pd.read_csv(properties_path)

    reference_year = pd.to_datetime(
        properties["transaction_date"], format="mixed", errors="coerce"
    ).dt.year.max()
    validate_clients(clients, reference_year=reference_year)
    validate_properties(properties)
    print("All data validation rules passed.")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "streamlit_dashboard"))
    ROOT = Path(__file__).resolve().parent.parent
    run_validation(
        str(ROOT / "data" / "raw" / "clients.csv"), str(ROOT / "data" / "raw" / "properties.csv")
    )
