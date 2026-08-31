import pytest
import pandas as pd
import numpy as np
from src.ols_analysis import run_ols_model

def test_run_ols_model_success():
    # Set seed for deterministic test data
    np.random.seed(42)
    x1 = np.random.normal(size=20)
    x2 = np.random.normal(size=20)
    x1_x2 = x1 * x2
    y = 5.0 + 2.0 * x1 - 3.0 * x2 + 1.5 * x1_x2 + np.random.normal(scale=0.1, size=20)
    
    df = pd.DataFrame({
        "Y": y,
        "X1": x1,
        "X2": x2,
        "X1_X2": x1_x2
    })
    
    res = run_ols_model(df, "Y", "X1", "X2", "X1_X2")
    
    assert res["status"] == "SUCCESS"
    assert "const" in res["coefficients"]
    assert "X1" in res["coefficients"]
    assert "X2" in res["coefficients"]
    assert "X1_X2" in res["coefficients"]
    assert res["n"] == 20
    assert 0.9 < res["r2"] <= 1.0

def test_run_ols_model_missing_values():
    df = pd.DataFrame({
        "Y": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
        "X1": [2.0, 4.0, 6.0, 8.0, 10.0, np.nan],
        "X2": [1.0, 3.0, 5.0, np.nan, 9.0, 11.0],
        "X1_X2": [2.0, 12.0, 30.0, 56.0, 90.0, 0.0]
    })
    
    # Complete cases will keep rows 0, 1, 4 (only 3 observations)
    res = run_ols_model(df, "Y", "X1", "X2", "X1_X2")
    
    # This should fail due to insufficient observations (minimum 5 required)
    assert res["status"] == "FAILED"
    assert "Insufficient observations" in res["error_message"]

def test_run_ols_model_zero_variance():
    df = pd.DataFrame({
        "Y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "X1": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0],  # zero variance
        "X2": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "X1_X2": [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    })
    
    res = run_ols_model(df, "Y", "X1", "X2", "X1_X2")
    assert res["status"] == "FAILED"
    assert "Zero variance detected" in res["error_message"]
