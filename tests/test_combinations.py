import pytest
import pandas as pd
import numpy as np
from src.combination_generator import generate_combinations, calculate_expected_combinations, create_axb_variables

def test_combination_counts():
    assert calculate_expected_combinations(3) == 3
    assert calculate_expected_combinations(4) == 6
    assert calculate_expected_combinations(14) == 91
    assert calculate_expected_combinations(0) == 0
    assert calculate_expected_combinations(1) == 0

def test_generate_combinations():
    vars_list = ["X1", "X2", "X3"]
    pairs = generate_combinations(vars_list)
    
    assert len(pairs) == 3
    assert ("X1", "X2") in pairs
    assert ("X1", "X3") in pairs
    assert ("X2", "X3") in pairs
    assert ("X2", "X1") not in pairs  # uniqueness & order check

def test_create_axb_variables():
    df = pd.DataFrame({
        "A": [2.0, 3.0, 4.0],
        "B": [5.0, 10.0, 2.0]
    })
    
    pairs = [("A", "B")]
    res_df, cols = create_axb_variables(df, pairs)
    
    assert "A_B" in cols
    assert "A_B" in res_df.columns
    np.testing.assert_array_equal(res_df["A_B"].values, [10.0, 30.0, 8.0])
