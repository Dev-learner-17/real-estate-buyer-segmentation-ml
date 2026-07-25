import pytest
import pandas as pd
from src.utils.data_loader import safe_load_csv, safe_load_json

def test_safe_load_csv(tmp_path):
    # Create a dummy CSV
    csv_file = tmp_path / "test.csv"
    csv_file.write_text("a,b\n1,2\n3,4")
    
    df = safe_load_csv(csv_file)
    assert not df.empty
    assert list(df.columns) == ["a", "b"]

def test_safe_load_csv_missing():
    df = safe_load_csv("nonexistent.csv")
    assert df.empty

def test_safe_load_json(tmp_path):
    # Create a dummy JSON
    json_file = tmp_path / "test.json"
    json_file.write_text('{"key": "value"}')
    
    data = safe_load_json(json_file)
    assert data["key"] == "value"

def test_safe_load_json_missing():
    data = safe_load_json("nonexistent.json")
    assert isinstance(data, dict)
    assert len(data) == 0
